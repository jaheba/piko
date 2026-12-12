"""Eager dataframes and grouped operations."""

from datetime import datetime, timedelta
from itertools import repeat, zip_longest
from math import isnan

# Monty exposes iterable and iterator types through typing.
from typing import Iterable, Iterator, Literal, cast  # noqa: UP035

import piko
from piko import _execution, _reshape, _time
from piko._concat import _concat_horizontal, concat
from piko._construct import (
    _constructor_columns,
    _constructor_schema,
    _constructor_sequence,
)
from piko._equality import _equal_columns
from piko._eval import (
    _eager_column,
)
from piko._execution import (
    _ColumnExpr,
    _expression,
    _ExpressionArg,
    _expressions,
)
from piko._expr import (
    _UNSET,
    Expr,
    _column,
    _contains_op,
    _ddof_arg,
    _into_expr,
    _output_name,
    _quantile_args,
    _QuantileMethod,
    _Quantiles,
    max_horizontal,
    mean_horizontal,
    min_horizontal,
    sum_horizontal,
)
from piko._join import (
    JoinHow,
    JoinOrder,
    JoinValidation,
    _asof_indices,
    _asof_tolerance,
    _indexed_join_indices,
    _join_indices,
    _join_key_type,
    _join_keys,
    _membership_join_rows,
    _predicate_join_indices,
)
from piko._order import _extreme_indices
from piko._positions import (
    _gather_positions,
    _gather_values,
    _position,
    _stride,
)
from piko._schema import (
    _FLOATS,
    _INTEGERS,
    _NUMBERS,
    _NUMERIC_TYPES,
    Boolean,
    Cell,
    Columns,
    Datetime,
    Null,
    Scalar,
    UInt32,
    Value,
    _check_int,
    _datetime_key,
    _enumerate_rows,
    _export_cell,
    _export_values,
    _group_rows,
    _input_column,
    _is_struct,
    _iter_column_rows,
    _literal_operand,
    _name,
    _row_keys,
    _scalar_type,
)
from piko._series import (
    Series,
    _broadcast_arithmetic,
    _indices,
    _is_array,
    _series,
)
from piko._stats import _distinct_mask
from piko._vector import (
    _broadcast,
    _row_local,
    evaluate,
)
from piko.selectors import _expand
from piko.selectors import all as all_columns

_DISPLAY_TYPES = {
    "Boolean": "bool",
    **{
        dtype: dtype.replace("UInt", "u")
        .replace("Int", "i")
        .replace("Float", "f")
        for dtype in _NUMBERS
    },
    "String": "str",
    "Null": "null",
}


_SchemaEntry = str | tuple[str, str | None]
_FrameSchema = (
    dict[str, str | None] | list[_SchemaEntry] | tuple[_SchemaEntry, ...]
)


def _display_cell(value: Cell) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (tuple, dict)):
        return str(_export_cell(value))
    if isinstance(value, str) and not value.isprintable():
        # Escape control characters so each value occupies one table line.
        return "".join(
            char if char.isprintable() else repr(char)[1:-1] for char in value
        )
    return str(value)


def _frame(columns: Columns, schema: dict[str, str], height: int) -> DataFrame:
    """Build a result with its computed schema, even when it has no rows."""
    frame = object.__new__(DataFrame)
    frame._columns = columns
    frame._schema = schema
    frame.schema = schema.copy()
    frame.columns = list(columns)
    frame._height = height
    frame.height, frame.width = height, len(columns)
    frame.dtypes = list(schema.values())
    frame.shape = (frame.height, frame.width)
    return frame


class DataFrame:
    """An eager dataframe with ordered, homogeneous columns.

    Transformations return new frames and preserve the input frame.
    """

    def __init__(
        self,
        data: dict[str, Iterable[Value] | Series]
        | Series
        | Iterable[Iterable[Value] | Series]
        | None = None,
        schema: _FrameSchema | None = None,
        *,
        schema_overrides: dict[str, str | None] | None = None,
        orient: Literal["row", "col"] | None = None,
    ) -> None:
        """Build a frame from columns, rows, or an empty schema."""
        if orient not in (None, "row", "col"):
            raise ValueError("orient must be 'row', 'col', or None")
        if schema_overrides is not None and not isinstance(
            schema_overrides, dict
        ):
            raise TypeError(
                "schema_overrides must be a dict of column names to types"
            )

        declared = _constructor_schema(schema)
        overrides = _constructor_schema(schema_overrides)
        data, height = _constructor_columns(
            data, list(declared), orient, match_names=isinstance(schema, dict)
        )

        self._columns: Columns = {}
        self._schema: dict[str, str] = {}
        self._height = height
        for name, values in data.items():
            _name(name)
            target = overrides.get(name, declared.get(name))
            if _is_array(values):
                values = Series(name, values)
            if isinstance(values, Series):
                if target is not None and target != values.dtype:
                    values = values.cast(target)
                dtype, cells = values.dtype, values._values
            else:
                source = _constructor_sequence(values, f"column {name!r}")
                dtype, cells = _input_column(
                    name, source, target, promote_numeric=True
                )
            if self._columns and len(cells) != self._height:
                raise ValueError("Piko columns must all have the same length")
            self._height = len(cells)
            self._schema[name], self._columns[name] = dtype, cells
        # Plain attributes also expose metadata in Monty.
        self.schema = self._schema.copy()
        self.columns = list(self._columns)
        self.height, self.width = self._height, len(self._columns)
        self.dtypes = list(self._schema.values())
        self.shape = (self.height, self.width)

    def __len__(self) -> int:
        """Return the number of rows, including rows with nulls."""
        return self._height

    def _arith(self, op, other, *, reverse=False):
        if not isinstance(other, DataFrame):
            if isinstance(other, Series):
                values = _broadcast_arithmetic(other, self._height)
            else:
                values = None
            columns: Columns = {}
            schema: dict[str, str] = {}
            for name, column in self._columns.items():
                left_type = self._schema[name]
                if isinstance(other, Series):
                    right_type, operand = other.dtype, values
                else:
                    # Each column can give the same scalar a different width.
                    try:
                        right_type, value = _literal_operand(other, left_type)
                    except TypeError:
                        return NotImplemented
                    operand = repeat(value, self._height)
                if reverse:
                    schema[name], columns[name] = _eager_column(
                        op, operand, right_type, column, left_type
                    )
                else:
                    schema[name], columns[name] = _eager_column(
                        op,
                        column,
                        left_type,
                        operand,
                        right_type,
                        scalar=None if isinstance(other, Series) else other,
                    )
            return _frame(columns, schema, self._height)

        height = max(self._height, other._height)
        columns = {}
        schema = {}
        for left, right in zip_longest(self._columns, other._columns):
            name = right if left is None else left
            if name in schema:
                raise ValueError(f"duplicate output column {name!r}")

            if left is None or right is None:
                # An unpaired column contributes its name and type, but no values.
                schema[name] = (
                    self._schema[left]
                    if right is None
                    else other._schema[right]
                )
                columns[name] = [None] * height
                continue

            dtype, result = _eager_column(
                op,
                self._columns[left],
                self._schema[left],
                other._columns[right],
                other._schema[right],
            )
            schema[name], columns[name] = dtype, result
        return _frame(columns, schema, height)

    def __add__(self, other):
        """Add cells by position or concatenate matching text values."""
        return self._arith("add", other)

    def __radd__(self, other):
        """Add a left operand to each cell, preserving operand order."""
        return self._arith("add", other, reverse=True)

    def __sub__(self, other):
        """Subtract by position, broadcasting a Series across columns."""
        return self._arith("sub", other)

    def __rsub__(self, other):
        """Subtract each cell from the corresponding left operand."""
        return self._arith("sub", other, reverse=True)

    def __mul__(self, other):
        """Multiply cells by position, broadcasting scalars to all cells."""
        return self._arith("mul", other)

    def __rmul__(self, other):
        """Multiply a left operand by the corresponding frame values."""
        return self._arith("mul", other, reverse=True)

    def __truediv__(self, other):
        """Divide aligned cells using floating-point division."""
        return self._arith("div", other)

    def __rtruediv__(self, other):
        """Divide the left operand by each corresponding cell."""
        return self._arith("div", other, reverse=True)

    def __floordiv__(self, other):
        """Divide aligned cells and round each quotient down."""
        return self._arith("floordiv", other)

    def __rfloordiv__(self, other):
        """Divide by each cell and round the quotient down."""
        return self._arith("floordiv", other, reverse=True)

    def __mod__(self, other):
        """Return cellwise remainders or null for integer division by zero."""
        return self._arith("mod", other)

    def __rmod__(self, other):
        """Take remainders with each frame value as the divisor."""
        return self._arith("mod", other, reverse=True)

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
        expressions: tuple[Expr | Series, ...],
        columns: Columns,
        schema: dict[str, str],
        *,
        height: int | None = None,
        schema_only: bool = False,
        shift_history=None,
    ) -> DataFrame:
        """Evaluate expressions against the original frame and update the output columns."""
        if not expressions:
            raise ValueError("expected at least one column expression")
        scalar_names = []
        seen = set()
        for source in expressions:
            expanded = (
                [source]
                if isinstance(source, Series)
                else _expand(source, self._schema)
            )
            for expr in expanded:
                name = (
                    _name(expr.name)
                    if isinstance(expr, Series)
                    else _output_name(expr)
                )
                if name in seen:
                    raise ValueError(f"duplicate output column {name!r}")
                seen.add(name)
                if isinstance(expr, Series):
                    dtype, values, scalar = expr.dtype, expr._values, False
                else:
                    dtype, values, scalar = evaluate(
                        expr,
                        self._columns,
                        self._schema,
                        self._height,
                        schema_only=schema_only,
                        shift_history=None
                        if shift_history is None
                        else shift_history.setdefault(name, {}),
                    )
                if schema_only:
                    schema[name], columns[name] = dtype, []
                    continue
                if scalar:
                    scalar_names.append(name)
                elif height is None:
                    height = len(values)
                elif len(values) != height:
                    raise ValueError(
                        "expression length does not match the output height"
                    )
                schema[name], columns[name] = dtype, values
        if height is None:
            height = 1 if columns else 0
        for name in scalar_names:
            columns[name] = columns[name] * height
        return _frame(columns, schema, height)

    def lazy(self) -> piko.LazyFrame:
        """Start a deferred query over this frame."""
        from piko._lazy import LazyFrame

        return LazyFrame(self)

    select = _execution.select

    def _reduce_columns(self, op: str) -> DataFrame:
        expressions = [Expr(op, _column(name)) for name in self._columns]
        return self.select(*expressions) if expressions else _frame({}, {}, 1)

    def min(self) -> DataFrame:
        """Return one row with the smallest value in each column."""
        return self._reduce_columns("min")

    def max(self) -> DataFrame:
        """Return one row with the largest value in each column."""
        return self._reduce_columns("max")

    def _numeric_summary(self, op: str, *args: Expr | Scalar) -> DataFrame:
        types = _NUMBERS if op == "quantile" else _NUMERIC_TYPES
        if op in ("sum", "mean"):
            types = (*types, Null)
        expressions = tuple(
            Expr(op, _column(name), *args)
            for name, dtype in self._schema.items()
            if dtype in types
        )
        # Preserve the input layout and types of columns without a numeric result.
        columns: Columns = {name: [None] for name in self._columns}
        schema = self._schema.copy()
        if not expressions:
            return _frame(columns, schema, 1)
        return self._project(expressions, columns, schema, height=1)

    def sum(self) -> DataFrame:
        """Return one row of column sums, skipping nulls.

        Unsupported columns yield null.
        """
        return self._numeric_summary("sum")

    def mean(self) -> DataFrame:
        """Return one row of column means, skipping nulls.

        Unsupported columns yield null.
        """
        return self._numeric_summary("mean")

    def sum_horizontal(self, *, ignore_nulls: bool = True) -> Series:
        """Return the sum across each row as a Series named "sum"."""
        return self.select(
            sum=sum_horizontal(all_columns(), ignore_nulls=ignore_nulls)
        ).to_series()

    def mean_horizontal(self, *, ignore_nulls: bool = True) -> Series:
        """Return the mean across each row as a Series named "mean"."""
        return self.select(
            mean=mean_horizontal(all_columns(), ignore_nulls=ignore_nulls)
        ).to_series()

    def min_horizontal(self) -> Series:
        """Return the smallest value in each row as a Series named "min"."""
        return self.select(min=min_horizontal(all_columns())).to_series()

    def max_horizontal(self) -> Series:
        """Return the largest value in each row as a Series named "max"."""
        return self.select(max=max_horizontal(all_columns())).to_series()

    def hstack(
        self, columns: DataFrame | list[Series] | tuple[Series, ...]
    ) -> DataFrame:
        """Append columns with the same height and distinct names."""
        other = (
            columns if isinstance(columns, DataFrame) else DataFrame(columns)
        )
        if not other._columns:
            return _frame(self._columns, self._schema, self._height)
        if other._height != self._height:
            raise ValueError("hstack requires equal heights")
        return _concat_horizontal((self, other), extend=False)

    def vstack(self, other: DataFrame) -> DataFrame:
        """Append rows from another frame with the same ordered schema."""
        return concat((self, other))

    def count(self) -> DataFrame:
        """Return one row with the number of non-null values in each column."""
        return self._reduce_columns("count")

    def null_count(self) -> DataFrame:
        """Return one row with the number of nulls in each column."""
        return self._reduce_columns("null_count")

    def equals(self, other: DataFrame, *, null_equal: bool = True) -> bool:
        """Check column order and compare values row by row."""
        if not isinstance(other, DataFrame):
            raise TypeError("DataFrame.equals requires another DataFrame")
        if not isinstance(null_equal, bool):
            raise TypeError("null_equal must be a bool")
        if self._height != other._height or tuple(self._columns) != tuple(
            other._columns
        ):
            return False
        return all(
            _equal_columns(
                values,
                other._columns[name],
                self._schema[name],
                other._schema[name],
                null_equal,
            )
            for name, values in self._columns.items()
        )

    def is_empty(self) -> bool:
        """Return whether the frame has zero rows, regardless of its width."""
        return self._height == 0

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

    with_columns = _execution.with_columns

    def _take(self, rows: list[int] | range) -> DataFrame:
        """Gather rows in the given index order while retaining the schema."""
        columns = {
            name: [values[i] for i in rows]
            for name, values in self._columns.items()
        }
        return _frame(columns, self._schema, len(rows))

    def _clone(self) -> DataFrame:
        # Transformations do not mutate columns. Give the result independent
        # public metadata while sharing the unchanged column buffers.
        return _frame(self._columns, self._schema, self._height)

    def _slice_rows(self, rows: slice) -> DataFrame:
        columns = {
            name: values[rows] for name, values in self._columns.items()
        }
        # A zero-column frame can still have rows.
        return _frame(columns, self._schema, len(range(self._height)[rows]))

    filter = _execution.filter

    def _key_values(self, key):
        expr = _expression(key)
        dtype, values, scalar = evaluate(
            expr, self._columns, self._schema, self._height
        )
        return dtype, _broadcast(values, scalar, self._height)

    def _sort_keys(self, columns):
        return [
            self._key_values(expr)
            for source in _expressions(columns)
            for expr in _expand(source, self._schema)
        ]

    sort = _execution.sort
    _sort_prefix = _execution._sort_prefix

    def top_k(self, k: int, *, by: _ExpressionArg, reverse=False) -> DataFrame:
        """Return up to k rows with the largest sort keys."""
        return self._take(
            _extreme_indices(
                self._height, self._sort_keys((by,)), k, True, reverse
            )
        )

    def bottom_k(
        self, k: int, *, by: _ExpressionArg, reverse=False
    ) -> DataFrame:
        """Return up to k rows with the smallest sort keys."""
        return self._take(
            _extreme_indices(
                self._height, self._sort_keys((by,)), k, False, reverse
            )
        )

    head = _execution.head

    def _names(self, args):
        result = []
        for source in _expressions(args):
            for expr in _expand(source, self._schema):
                if expr._op != "col":
                    raise TypeError("expected a column name or selector")
                name = expr._args[0]
                self._keys((name,))
                if name in result:
                    raise ValueError(f"duplicate column {name!r}")
                result.append(name)
        return result

    def rename(self, mapping, *, strict=True):
        """Rename columns together using a dictionary or a function.

        Set strict=False to ignore unknown names in a dictionary.
        """
        if not isinstance(mapping, dict):
            mapping = {name: mapping(name) for name in self._columns}
        if strict and mapping:
            self._keys(tuple(mapping))
        columns, schema = {}, {}
        for name, values in self._columns.items():
            target = _name(mapping.get(name, name))
            if target in schema:
                raise ValueError(f"duplicate output column {target!r}")
            columns[target], schema[target] = values, self._schema[name]
        return _frame(columns, schema, self._height)

    def drop(self, *columns, strict=True):
        """Drop columns, preserving the row count even if none remain.

        Set strict=False to ignore missing column names.
        """
        args = _expressions(columns)
        if not strict:
            args = tuple(
                expr
                for expr in args
                if expr._op != "col" or expr._args[0] in self._columns
            )
        names = self._names(args)
        return _frame(
            {n: v for n, v in self._columns.items() if n not in names},
            {n: t for n, t in self._schema.items() if n not in names},
            self._height,
        )

    def slice(self, offset, length=None):
        """Take up to length rows starting at offset.

        Negative offsets count from the end.
        """
        if type(offset) is not int or (
            length is not None and (type(length) is not int or length < 0)
        ):
            raise ValueError(
                "slice requires an integer offset and non-negative length"
            )
        # Intersect the requested interval with the frame after finding both ends.
        start = offset if offset >= 0 else self._height + offset
        stop = (
            self._height
            if length is None
            else min(self._height, start + length)
        )
        return self._slice_rows(slice(max(0, start), max(0, stop)))

    def tail(self, n=5):
        """Return the last n rows. A negative n skips the first abs(n) rows."""
        if type(n) is not int:
            raise TypeError("tail requires integer n")
        return self.slice(-n) if n else self.head(0)

    def with_row_index(self, name="index", offset=0):
        """Prepend a UInt32 row number column starting at offset."""
        _name(name)
        if name in self._schema:
            raise ValueError(f"duplicate output column {name!r}")
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a non-negative integer")
        _check_int(offset + max(0, self._height - 1), UInt32)
        return _frame(
            {
                name: list(range(offset, offset + self._height)),
                **self._columns,
            },
            {name: UInt32, **self._schema},
            self._height,
        )

    def iter_rows(
        self, *, named: bool = False
    ) -> Iterator[tuple[Value, ...] | dict[str, Value]]:
        """Export each row on demand as a tuple or a named dictionary."""
        columns = [
            _export_values(self._schema[name], values)
            for name, values in self._columns.items()
        ]
        rows = _iter_column_rows(columns, self._height)
        if named:
            names = tuple(self._columns)

            def named_row(row):
                return dict(zip(names, row))

            return map(named_row, rows)
        return rows

    def drop_nulls(self, subset=None):
        """Drop rows with a null in any selected column.

        By default, check every column.
        """
        names = (
            list(self._columns) if subset is None else self._names((subset,))
        )
        return self._take(
            [
                i
                for i in range(self._height)
                if all(self._columns[name][i] is not None for name in names)
            ]
        )

    def drop_nans(self, subset: _ExpressionArg | None = None) -> DataFrame:
        """Drop rows with a floating-point NaN in any selected column."""
        names = self._columns if subset is None else self._names((subset,))
        if subset is not None and any(
            self._schema[name] not in (*_NUMBERS, Null) for name in names
        ):
            raise TypeError("drop_nans requires numeric or Null columns")
        columns = [
            self._columns[name]
            for name in names
            if self._schema[name] in _FLOATS
        ]
        return self._take(
            [
                i
                for i in range(self._height)
                if all(
                    values[i] is None or not isnan(values[i])
                    for values in columns
                )
            ]
        )

    def fill_null(
        self,
        value=_UNSET,
        strategy=None,
        limit=None,
        *,
        matches_supertype=True,
    ) -> DataFrame:
        """Fill nulls by dtype for a scalar, or use a strategy or expression."""
        if not isinstance(matches_supertype, bool):
            raise TypeError("matches_supertype must be a bool")
        if value is None and strategy is None:
            raise ValueError("fill_null requires a value or a strategy")

        # Build the expression once to validate options, even on an empty frame.
        expr = all_columns().fill_null(value, strategy, limit)
        if strategy is not None or isinstance(value, Expr):
            return self.with_columns(expr)

        value_type = _scalar_type(value)
        types = (value_type, Null)
        if matches_supertype and value_type in _NUMBERS:
            types = (*_NUMBERS, Null)
        names = [
            name for name, dtype in self._schema.items() if dtype in types
        ]
        if not names:
            return _frame(self._columns, self._schema, self._height)
        return self.with_columns(
            [_column(name).fill_null(value) for name in names]
        )

    def fill_nan(self, value: Scalar | Expr) -> DataFrame:
        """Replace NaNs in floating-point columns and preserve nulls."""
        if not any(dtype in _FLOATS for dtype in self._schema.values()):
            return _frame(self._columns, self._schema, self._height)
        return self.with_columns(
            [
                _column(name).fill_nan(value)
                for name, dtype in self._schema.items()
                if dtype in _FLOATS
            ]
        )

    def explode(
        self, columns, *more_columns, empty_as_null=False, keep_nulls=True
    ):
        """Expand list elements into rows, repeating the other columns.

        Selected lists must expand to equal lengths within each row. Empty
        lists emit no rows unless empty_as_null=True. Null lists emit one null
        by default.
        """
        names = self._names((columns, *more_columns))
        return _frame(
            *_reshape.explode(self, names, empty_as_null, keep_nulls)
        )

    def unnest(
        self,
        columns: _ExpressionArg | None = None,
        *more_columns: _ColumnExpr,
        separator: str | None = None,
    ) -> DataFrame:
        """Expand Struct fields into columns at the original column positions."""
        if separator is not None and not isinstance(separator, str):
            raise TypeError("unnest separator must be a string")
        if columns is None and not more_columns:
            names = [
                name
                for name, dtype in self._schema.items()
                if _is_struct(dtype)
            ]
        else:
            names = self._names((columns, *more_columns))
        return _frame(*_reshape.unnest(self, names, separator))

    def unpivot(
        self,
        on=None,
        *,
        index=None,
        variable_name="variable",
        value_name="value",
    ):
        """Stack columns into name and value pairs, repeating index values."""
        keys = [] if index is None else self._names((index,))
        names = (
            [name for name in self._columns if name not in keys]
            if on is None
            else self._names((on,))
        )
        return _frame(
            *_reshape.unpivot(
                self, names, keys, _name(variable_name), _name(value_name)
            )
        )

    def pivot(
        self,
        on,
        *,
        index=None,
        values=None,
        aggregate_function=None,
        maintain_order=True,
        sort_columns=False,
        separator="_",
    ):
        """Turn distinct keys into columns in first-seen order by default.

        Provide an aggregate function when several rows map to the same output
        cell.
        """
        categories = self._names((on,))
        if index is None and values is None:
            raise ValueError("pivot requires index or values")
        keys = self._names((index,)) if index is not None else []
        names = self._names((values,)) if values is not None else []
        if index is None:
            keys = [
                name
                for name in self._columns
                if name not in categories and name not in names
            ]
        if values is None:
            names = [
                name
                for name in self._columns
                if name not in categories and name not in keys
            ]
        return _frame(
            *_reshape.pivot(
                self,
                categories,
                keys,
                names,
                aggregate_function,
                sort_columns,
                separator,
            )
        )

    def reverse(self) -> DataFrame:
        """Return a frame with its rows in reverse order."""
        return self._slice_rows(slice(None, None, -1))

    def _distinct_keys(self, names, reverse=False):
        keys = [(self._schema[name], self._columns[name]) for name in names]
        return _row_keys(keys, self._height, reverse)

    def _row_mask(self, op: str) -> Series:
        keys = self._distinct_keys(self._columns)
        return _series("", Boolean, _distinct_mask(keys, op))

    def is_duplicated(self) -> Series:
        """Return true for every row whose values occur more than once."""
        return self._row_mask("is_duplicated")

    def is_unique(self) -> Series:
        """Return true for rows whose values occur exactly once."""
        return self._row_mask("is_unique")

    def n_unique(self, subset: _ExpressionArg | None = None) -> int:
        """Count distinct rows, optionally after projecting selected expressions."""
        if subset is not None:
            projected = self.select(subset)
            return (
                projected.n_unique()
                if projected._columns
                else int(self._height > 0)
            )
        return len(set(self._distinct_keys(self._columns)))

    def partition_by(
        self,
        by: _ExpressionArg,
        *more_by: _ColumnExpr,
        maintain_order: bool = True,
        include_key: bool = True,
        as_dict: bool = False,
    ):
        """Split into one frame per key in first-seen group order."""
        if not all(
            isinstance(flag, bool)
            for flag in (maintain_order, include_key, as_dict)
        ):
            raise TypeError("partition_by flags must be bools")
        names = self._names((by, *more_by))
        if not names:
            raise ValueError("partition_by requires at least one key")
        keys = [(self._schema[name], self._columns[name]) for name in names]
        groups = _group_rows(keys, self._height)
        frame = self if include_key else self.drop(*names)
        if as_dict:

            def export_key(value):
                if isinstance(value, datetime):
                    return _datetime_key(value)
                return _export_cell(value)

            return {
                tuple(
                    export_key(column[rows[0]]) for _, column in keys
                ): frame._take(rows)
                for rows in groups
            }
        return [frame._take(rows) for rows in groups]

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

        row_keys = self._distinct_keys(keys, reverse=keep == "last")
        if keep == "none":
            # Mark repeated keys while preserving the insertion order of singletons.
            singletons = {}
            for row, key in _enumerate_rows(row_keys, self._height):
                singletons[key] = None if key in singletons else row
            return self._take(
                [row for row in singletons.values() if row is not None]
            )

        rows = (
            range(self._height - 1, -1, -1)
            if keep == "last"
            else range(self._height)
        )
        seen = set()
        retained: list[int] = []
        for row, key in zip_longest(rows, row_keys):
            if key not in seen:
                seen.add(key)
                retained.append(row)
        if keep == "last":
            # Reverse the backward scan so selected rows retain input order.
            retained.reverse()
        return self._take(retained)

    def _join_key_expressions(self, keys: _ExpressionArg) -> list[Expr]:
        expressions = [
            expr
            for source in _expressions((keys,))
            for expr in _expand(source, self._schema)
        ]
        if not expressions:
            raise ValueError("join requires at least one key")
        if any(_contains_op(expr, ("alias",)) for expr in expressions):
            raise ValueError(
                "alias is not allowed in a join key; use with_columns first"
            )
        if len({_output_name(expr) for expr in expressions}) != len(
            expressions
        ):
            raise ValueError("join expects distinct key names")
        return expressions

    def join(
        self,
        other: DataFrame,
        on: _ExpressionArg | None = None,
        how: JoinHow = "inner",
        *,
        left_on: _ExpressionArg | None = None,
        right_on: _ExpressionArg | None = None,
        suffix: str = "_right",
        validate: JoinValidation = "m:m",
        nulls_equal: bool = False,
        coalesce: bool | None = None,
        maintain_order: JoinOrder | None = None,
    ) -> DataFrame:
        """Join two frames on compatible key columns or expressions.

        Use `on` for shared names or `left_on` and `right_on` for separate names.
        Null keys match only with `nulls_equal=True`.
        """
        if not isinstance(other, DataFrame):
            raise TypeError("join expects a DataFrame on the right")
        if how not in (
            "inner",
            "left",
            "right",
            "cross",
            "full",
            "semi",
            "anti",
        ):
            raise ValueError(f"unsupported join mode {how!r}")
        if validate not in ("m:m", "1:1", "1:m", "m:1"):
            raise ValueError(f"invalid join validation {validate!r}")
        if not isinstance(suffix, str):
            raise TypeError("join suffix must be a string")
        if not isinstance(nulls_equal, bool):
            raise TypeError("nulls_equal must be a bool")
        if coalesce is not None and not isinstance(coalesce, bool):
            raise TypeError("coalesce must be a bool or None")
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

        if how == "cross":
            if on is not None or left_on is not None or right_on is not None:
                raise ValueError("cross joins do not take join keys")
            if validate != "m:m":
                raise ValueError("cross joins require m:m validation")
            # Resolve names and collisions before allocating the output columns.
            result = self._joined(other, [], [], (), (), suffix)
            right_first = maintain_order in ("right", "right_left")
            columns = {}
            names = iter(result._columns)
            for frame, repeats, contiguous in (
                (self, other._height, not right_first),
                (other, self._height, right_first),
            ):
                for values in frame._columns.values():
                    columns[next(names)] = (
                        [value for value in values for _ in range(repeats)]
                        if contiguous and repeats
                        else values * repeats
                    )
            return _frame(
                columns, result._schema, self._height * other._height
            )

        if on is not None:
            if left_on is not None or right_on is not None:
                raise ValueError(
                    "cannot use 'on' in conjunction with 'left_on' or 'right_on'"
                )
            left_on = right_on = on
        if left_on is None and right_on is None:
            raise ValueError("must specify `on` OR `left_on` and `right_on`")
        if left_on is None or right_on is None:
            raise ValueError("'left_on' requires corresponding 'right_on'")

        left_keys = self._join_key_expressions(left_on)
        right_keys = other._join_key_expressions(right_on)
        if len(left_keys) != len(right_keys):
            raise ValueError(
                "left and right join keys must have the same length"
            )
        left_names = tuple(_output_name(expr) for expr in left_keys)
        right_names = tuple(_output_name(expr) for expr in right_keys)
        left_columns = []
        right_columns = []
        for left_expr, right_expr, left_key, right_key in zip(
            left_keys, right_keys, left_names, right_names
        ):
            left_type, left = self._key_values(left_expr)
            right_type, right = other._key_values(right_expr)
            key_type = _join_key_type(left_type, right_type)
            if key_type is None:
                key = (
                    repr(left_key)
                    if left_key == right_key
                    else f"{left_key!r} and {right_key!r}"
                )
                raise TypeError(
                    f"join key {key} has types {left_type} and {right_type}"
                )
            # Python ints and already-rounded floats retain their values
            # when widened, so neither key column needs a copy.
            left_columns.append((key_type, left))
            right_columns.append((key_type, right))

        if how in ("semi", "anti"):
            rows = _membership_join_rows(
                left_columns,
                right_columns,
                how == "semi",
                nulls_equal,
            )
            return self._take(rows)

        # A computed key has no source column to merge with its counterpart.
        named_keys = all(
            expr._op == "col" for expr in (*left_keys, *right_keys)
        )
        merge_keys = named_keys and (
            how != "full" if coalesce is None else coalesce
        )

        if how == "right":
            reverse_validation = {"1:m": "m:1", "m:1": "1:m"}.get(
                validate, validate
            )
            reverse_order = (
                "right_left"
                if maintain_order in ("left", "left_right")
                else "left_right"
            )
            right_rows, left_rows = _join_indices(
                right_columns,
                left_columns,
                how="left",
                validate=reverse_validation,
                nulls_equal=nulls_equal,
                maintain_order=reverse_order,
                sides=("right", "left"),
            )
            return self._joined(
                other,
                left_rows,
                right_rows,
                left_names if merge_keys else (),
                (),
                suffix,
            )

        left_rows, right_rows = _join_indices(
            left_columns,
            right_columns,
            how=how,
            validate=validate,
            nulls_equal=nulls_equal,
            maintain_order=maintain_order,
        )
        return self._joined(
            other,
            left_rows,
            right_rows,
            (),
            right_names if merge_keys else (),
            suffix,
            full_keys=dict(zip(left_names, right_columns))
            if how == "full" and merge_keys
            else None,
        )

    def _joined(
        self,
        other,
        left_rows,
        right_rows,
        omit_left,
        omit_right,
        suffix,
        *,
        full_keys=None,
    ):
        columns = {}
        schema = {}
        for source, indices, omitted in (
            (self, left_rows, omit_left),
            (other, right_rows, omit_right),
        ):
            whole = isinstance(indices, range) and indices == range(
                source._height
            )
            for name, values in source._columns.items():
                if name in omitted:
                    continue
                output = (
                    name + suffix
                    if name in columns
                    and name in self._schema
                    and name not in omit_left
                    else name
                )
                if output in schema:
                    raise ValueError(
                        f"duplicate join output column {output!r}"
                    )
                # As-of and unique lookup joins can retain one side intact.
                columns[output] = (
                    values
                    if whole
                    else [
                        values[i] if i is not None else None for i in indices
                    ]
                )
                schema[output] = source._schema[name]

        # Only coalesced full joins expose values from both sides in one
        # key column. Its schema must cover both ranges even for zero rows.
        if full_keys:
            for name, (dtype, values) in full_keys.items():
                schema[name] = dtype
                column = columns[name]
                for i in range(len(left_rows)):
                    if left_rows[i] is None:
                        column[i] = values[right_rows[i]]
        return _frame(columns, schema, len(left_rows))

    def join_asof(
        self,
        other,
        *,
        on: _ColumnExpr | None = None,
        left_on: _ColumnExpr | None = None,
        right_on: _ColumnExpr | None = None,
        by=None,
        by_left=None,
        by_right=None,
        strategy="backward",
        tolerance=None,
        suffix="_right",
        allow_exact_matches=True,
        check_sortedness=True,
        coalesce: bool = True,
    ) -> DataFrame:
        """Match rows by a sorted key within each group.

        By default, take the last right key at or before the left key. Use
        strategy="forward" for the next key or "nearest" for the closest.
        Set tolerance to limit the distance. Sort both inputs within groups.
        """
        if not isinstance(other, DataFrame):
            raise TypeError("join_asof expects a DataFrame on the right")
        if not isinstance(suffix, str):
            raise TypeError("join suffix must be a string")
        if not isinstance(coalesce, bool):
            raise TypeError("coalesce must be a bool")
        if on is not None:
            if left_on is not None or right_on is not None:
                raise ValueError("use on or separate as-of keys")
            left_on = right_on = on
        if by is not None:
            if by_left is not None or by_right is not None:
                raise ValueError("use by or separate partition keys")
            by_left = by_right = by
        left_by = () if by_left is None else _join_keys(by_left)
        right_by = () if by_right is None else _join_keys(by_right)
        if len(left_by) != len(right_by):
            raise ValueError("as-of partition keys must have matching lengths")
        if left_on is None or right_on is None:
            raise ValueError(
                "join_asof requires on or both left_on and right_on"
            )
        left = self._join_key_expressions(left_on)
        right = other._join_key_expressions(right_on)
        if len(left) != 1 or len(right) != 1:
            raise ValueError("join_asof expects a single key on each side")
        left_type, left_values = self._key_values(left[0])
        right_type, right_values = other._key_values(right[0])
        if left_type != right_type:
            raise TypeError("as-of key types must match")
        if left_type not in (
            "Null",
            *_NUMBERS,
            "Date",
            "Datetime",
            "Duration",
            "String",
        ):
            raise TypeError(f"cannot join_asof on {left_type} keys")
        if left_type == "String" and strategy == "nearest":
            raise TypeError(
                "nearest as-of joins require numeric or temporal keys"
            )
        tolerance = _asof_tolerance(left_type, tolerance)
        if left_type == Datetime:
            # Search and measure tolerance on the same timeline as equality joins.
            left_values = [
                None if v is None else _datetime_key(v) for v in left_values
            ]
            right_values = [
                None if v is None else _datetime_key(v) for v in right_values
            ]
        if left_by:
            self._keys(left_by)
            other._keys(right_by)
            for a, b in zip(left_by, right_by):
                if self._schema[a] != other._schema[b]:
                    raise TypeError("as-of partition key types must match")
        matches = _asof_indices(
            left_values,
            right_values,
            [(self._schema[n], self._columns[n]) for n in left_by],
            [(other._schema[n], other._columns[n]) for n in right_by],
            strategy,
            tolerance,
            allow_exact_matches,
            check_sortedness,
        )
        omitted = right_by
        if (
            coalesce
            and left[0]._op == right[0]._op == "col"
            and left[0]._args == right[0]._args
        ):
            omitted = (*right[0]._args, *omitted)
        return self._joined(
            other, range(self._height), matches, (), omitted, suffix
        )

    def group_by(
        self,
        *columns: _ExpressionArg,
        maintain_order: bool = False,
        **named_keys: Expr | Scalar,
    ) -> piko.GroupBy:
        """Group by column names, keeping groups in first-seen order."""
        if not isinstance(maintain_order, bool):
            raise TypeError("maintain_order must be a bool")
        keys = [
            expr
            for source in _expressions(columns, named_keys)
            for expr in _expand(source, self._schema)
        ]
        if not keys:
            raise ValueError("expected at least one column name")
        names = tuple(_output_name(key) for key in keys)
        if len(set(names)) != len(keys):
            raise ValueError("group_by expects distinct column names")
        key_data = [self._key_values(key) for key in keys]
        from piko._group import GroupBy

        return GroupBy(self, names, key_data)

    def upsample(
        self,
        time_column: str,
        *,
        every: str | timedelta,
        group_by: str | list[str] | tuple[str, ...] | None = None,
        maintain_order: bool = False,
    ) -> DataFrame:
        """Lay observations on a regular calendar, time, or integer grid."""
        self._keys((time_column,))
        if not isinstance(maintain_order, bool):
            raise TypeError("maintain_order must be a bool")
        dtype = self._schema[time_column]
        if dtype not in ("Date", "Datetime", *_INTEGERS):
            raise TypeError(
                "upsample requires a Date, Datetime, or integer index"
            )
        interval = _time._window_interval(
            every, dtype, positive=True, stride=True
        )
        names = () if group_by is None else _join_keys(group_by)
        if names:
            self._keys(names)
        axis = self._columns[time_column]
        groups = _group_rows(
            [(self._schema[name], self._columns[name]) for name in names],
            self._height,
        )
        columns: Columns = {name: [] for name in self._columns}
        height = 0
        for rows in groups:
            present = [row for row in rows if axis[row] is not None]
            values = [axis[row] for row in present]
            if not values:
                raise ValueError(
                    "cannot upsample a group with an all-null index"
                )
            _time._check_axis(values, dtype)
            for key, index in _time._upsample_indices(values, interval):
                row = None if index is None else present[index]
                for name, source in self._columns.items():
                    if name == time_column:
                        value = key
                    elif row is not None:
                        value = source[row]
                    elif name in names:
                        value = source[rows[0]]
                    else:
                        value = None
                    columns[name].append(value)
                height += 1
        return _frame(columns, self._schema, height)

    def interpolate(self) -> DataFrame:
        """Linearly fill gaps within columns, leaving endpoint nulls in place."""
        return self.with_columns(all_columns().interpolate())

    def group_by_dynamic(
        self,
        index_column: _ColumnExpr,
        *,
        every: str | timedelta,
        period: str | timedelta | None = None,
        offset: str | timedelta | None = None,
        include_boundaries: bool = False,
        closed: str = "left",
        label: str = "left",
        group_by: _ExpressionArg | None = None,
        start_by: str = "window",
    ) -> piko._group._WindowGroupBy:
        """Group sorted observations into fixed or calendar windows."""
        return self._window_group_by(
            index_column,
            group_by,
            include_boundaries,
            lambda dtype: _time._dynamic_plan(
                dtype, every, period, offset, closed, label, start_by
            ),
        )

    def rolling(
        self,
        index_column: _ColumnExpr,
        *,
        period: str | timedelta,
        offset: str | timedelta | None = None,
        closed: str = "right",
        group_by: _ExpressionArg | None = None,
    ) -> piko._group._WindowGroupBy:
        """Create a trailing window for each observation of a sorted index."""
        return self._window_group_by(
            index_column,
            group_by,
            False,
            lambda dtype: _time._rolling_plan(dtype, period, offset, closed),
        )

    def _window_group_by(
        self, index_column, group_by, include_boundaries, plan
    ):
        if not isinstance(include_boundaries, bool):
            raise TypeError("include_boundaries must be a bool")
        index = _expand(_expression(index_column), self._schema)
        if len(index) != 1:
            raise ValueError("window index must select exactly one column")
        index_name = _output_name(index[0])
        dtype, axis = self._key_values(index[0])
        if dtype not in ("Date", "Datetime", *_INTEGERS):
            raise TypeError(
                "window index must have type Date, Datetime, or integer"
            )
        windows = plan(dtype)
        keys = (
            [
                expr
                for source in _expressions((group_by,))
                for expr in _expand(source, self._schema)
            ]
            if group_by is not None
            else []
        )
        names = [_output_name(key) for key in keys]
        output_names = [*names, index_name]
        boundaries = ("_lower_boundary", "_upper_boundary")
        if include_boundaries:
            output_names.extend(boundaries)
        if len(set(output_names)) != len(output_names):
            raise ValueError("window output names must be distinct")

        key_data = [self._key_values(key) for key in keys]
        schema = {
            name: key_dtype for name, (key_dtype, _) in zip(names, key_data)
        }
        if include_boundaries:
            # Polars exposes Date window bounds as midnight Datetime values.
            schema.update(
                {
                    name: "Datetime" if dtype == "Date" else dtype
                    for name in boundaries
                }
            )
        schema[index_name] = dtype
        data = {name: [] for name in schema}
        row_order = None
        if key_data:
            partitions = _group_rows(key_data, self._height)
            # Interleaved groups need one shared ordering. Each overlapping
            # window then occupies a range instead of copying its row indices.
            if any(rows[-1] - rows[0] + 1 != len(rows) for rows in partitions):
                row_order = [row for rows in partitions for row in rows]
        else:
            partitions = (range(self._height),) if self._height else ()
        groups = []
        offset = 0
        for partition in partitions:
            values = [axis[row] for row in partition]
            _time._check_axis(values, dtype)
            for label, lower, upper, start, stop in windows(values):
                groups.append(range(offset + start, offset + stop))
                for name, (_, column) in zip(names, key_data):
                    data[name].append(column[partition[0]])
                data[index_name].append(
                    _check_int(label, dtype) if dtype in _INTEGERS else label
                )
                if include_boundaries:
                    if dtype == "Date":
                        lower, upper = (
                            _time._midnight(lower),
                            _time._midnight(upper),
                        )
                    elif dtype in _INTEGERS:
                        lower, upper = (
                            _check_int(lower, dtype),
                            _check_int(upper, dtype),
                        )
                    data[boundaries[0]].append(lower)
                    data[boundaries[1]].append(upper)
            offset += len(partition)
        frame = self
        if index[0]._op != "col":
            # Aggregations read the same computed index used to find windows.
            frame = _frame(
                {**self._columns, index_name: axis},
                {**self._schema, index_name: dtype},
                self._height,
            )
        from piko._group import _WindowGroupBy

        return _WindowGroupBy(frame, groups, data, schema, row_order)

    def get_column(self, name: str) -> Series:
        """Return a named column as a Series."""
        self._keys((name,))
        return _series(name, self._schema[name], self._columns[name])

    def get_columns(self) -> list[Series]:
        """Return a list of Series in column order."""
        return [self.get_column(name) for name in self._columns]

    def iter_columns(self) -> Iterator[Series]:
        """Yield one Series at a time in column order."""
        return iter(self.get_column(name) for name in self._columns)

    def get_column_index(self, name: str) -> int:
        """Return the zero-based position of a named column."""
        self._keys((name,))
        return list(self._columns).index(name)

    def to_series(self, index: int = 0) -> Series:
        """Return a column by position, defaulting to the first column.

        Negative indices count from the right.
        """
        return self.get_column(
            list(self._columns)[_position(index, self.width)]
        )

    def gather(self, indices, *, null_on_oob: bool = False) -> DataFrame:
        """Select rows by position, preserving duplicates and input order."""
        if isinstance(indices, (str, Expr)):
            keys = _expand(_expression(indices), self._schema)
            if len(keys) != 1:
                raise ValueError("gather expects exactly one index expression")
            dtype, indices, _ = evaluate(
                keys[0], self._columns, self._schema, self._height
            )
            if dtype not in _INTEGERS:
                raise TypeError("gather requires integer indices")
        elif isinstance(indices, Series):
            indices = indices._gather_indices()

        rows = _gather_positions(indices, self._height, null_on_oob)
        if isinstance(rows, slice):
            return self._slice_rows(rows)
        return _frame(
            {
                name: _gather_values(values, rows)
                for name, values in self._columns.items()
            },
            self._schema,
            len(rows),
        )

    def gather_every(self, n: int, offset: int = 0) -> DataFrame:
        """Take every nth row starting at offset."""
        return self._slice_rows(_stride(n, offset))

    def row(
        self, index: int, *, named: bool = False
    ) -> tuple[Value, ...] | dict[str, Value]:
        """Return a row as a tuple, or a dictionary with named=True."""
        position = _position(index, self._height)
        if named:
            return {
                name: _export_cell(values[position])
                for name, values in self._columns.items()
            }
        return tuple(
            _export_cell(values[position]) for values in self._columns.values()
        )

    def item(
        self, row: int | None = None, column: int | str | None = None
    ) -> Value:
        """Return a cell by row position and column name or position.

        Omit both arguments to extract the only value from a 1 by 1 frame.
        """
        if row is None and column is None:
            if self._height != 1 or len(self._columns) != 1:
                raise ValueError(
                    "item() without indices requires a 1 by 1 frame"
                )
            row, column = 0, 0
        if row is None or column is None:
            raise ValueError("item() requires both a row and a column")
        series = (
            self.get_column(column)
            if isinstance(column, str)
            else self.to_series(column)
        )
        return series.item(row)

    def _column_names(self, key) -> list[str]:
        if isinstance(key, Series):
            # Nulls in a Boolean column mask exclude those columns.
            if key.dtype == Boolean:
                key = [flag is True for flag in key._values]
            else:
                key = key._values
        names = list(self._columns)
        if isinstance(key, slice) and (
            isinstance(key.start, str) or isinstance(key.stop, str)
        ):
            # Name slices include the last column, unlike positional slices.
            start = (
                self.get_column_index(key.start)
                if isinstance(key.start, str)
                else key.start
            )
            stop = key.stop
            if isinstance(stop, str):
                stop = self.get_column_index(stop)
                if key.step is not None and key.step < 0:
                    # A numeric -1 would wrap back to the last column.
                    stop = stop - 1 if stop else None
                else:
                    stop += 1
            return names[slice(start, stop, key.step)]
        if isinstance(key, (list, tuple)):
            if not key:
                return []
            if all(isinstance(name, str) for name in key):
                self._keys(tuple(key))
                return list(key)
            if all(type(flag) is bool for flag in key):
                if len(key) != len(names):
                    raise ValueError(
                        "column mask length must equal the frame width"
                    )
                return [name for name, keep in zip(names, key) if keep]
        return [names[i] for i in _indices(key, len(names))]

    def _take_columns(self, names: list[str]) -> DataFrame:
        if len(set(names)) != len(names):
            raise ValueError("duplicate column names in selection")
        return _frame(
            {name: self._columns[name] for name in names},
            {name: self._schema[name] for name in names},
            self._height if names else 0,
        )

    def __getitem__(self, key):
        """Select a row, column, cell, or rectangular subset."""
        if isinstance(key, str):
            return self.get_column(key)
        if isinstance(key, Series):
            # Only integer Series select rows, even for empty or all-null inputs.
            if key.dtype in _INTEGERS:
                return self.gather(key)
            return self._take_columns(self._column_names(key))
        if (
            isinstance(key, tuple)
            and len(key) == 2
            and not all(isinstance(name, str) for name in key)
        ):
            rows, columns = key
            if isinstance(columns, str) or type(columns) is int:
                series = (
                    self.get_column(columns)
                    if isinstance(columns, str)
                    else self.to_series(columns)
                )
                return series[rows]
            return self.gather(rows)._take_columns(self._column_names(columns))
        if (
            isinstance(key, (list, tuple))
            and key
            and (
                all(isinstance(name, str) for name in key)
                or all(type(flag) is bool for flag in key)
            )
        ):
            return self._take_columns(self._column_names(key))
        return self.gather(key)

    def write_csv(self, file=None, *, include_header=True, separator=","):
        """Return CSV text or write it to a path or text stream."""
        from piko._io import write_csv

        return write_csv(self, file, include_header, separator)

    def write_parquet(
        self,
        file=None,
        *,
        compression="uncompressed",
        row_group_size=None,
        use_deprecated_int96_timestamps=False,
        use_legacy_lists=False,
        zstd_dict=None,
        page_entries=65536,
    ):
        """Return Parquet bytes using the optional piko-parquet package.

        Supply a path or binary stream to write the frame and return None. Use
        row_group_size to limit the number of rows per group.
        """
        from piko._io import _parquet

        return _parquet().write_parquet(
            self,
            file,
            compression=compression,
            row_group_size=row_group_size,
            use_deprecated_int96_timestamps=use_deprecated_int96_timestamps,
            use_legacy_lists=use_legacy_lists,
            zstd_dict=zstd_dict,
            page_entries=page_entries,
        )

    def write_json(self, file=None):
        """Return JSON records as text or write them to a path or stream."""
        from piko._io import write_json

        return write_json(self, file)

    def write_ndjson(self, file=None):
        """Write one JSON record per line, or return the text when no file is supplied."""
        from piko._io import write_ndjson

        return write_ndjson(self, file)

    def cast(self, dtypes, *, strict=True):
        """Cast all columns to one dtype or map names to target dtypes.

        With strict=False, failed conversions produce nulls.
        """
        mapping = (
            dtypes
            if isinstance(dtypes, dict)
            else {name: dtypes for name in self._columns}
        )
        if not mapping:
            return self._take(range(self._height))
        return self.with_columns(
            *(
                _column(name).cast(dtype, strict=strict)
                for name, dtype in mapping.items()
            )
        )

    def join_where(self, other, *predicates, suffix="_right"):
        """Return pairs of rows that satisfy all predicates."""
        if not predicates:
            raise ValueError("join_where requires at least one predicate")
        if not isinstance(other, DataFrame):
            raise TypeError("join expects a DataFrame on the right")
        if not isinstance(suffix, str):
            raise TypeError("join suffix must be a string")

        args = predicates[0] if len(predicates) == 1 else predicates
        if (
            isinstance(args, (list, tuple))
            and args
            and all(isinstance(arg, (str, Expr)) for arg in args)
        ):
            predicates = tuple(args)
        if not all(isinstance(arg, (str, Expr, bool)) for arg in predicates):
            predicate = predicates[0]
            for extra in predicates[1:]:
                predicate = predicate & extra
            return self.join(other, how="cross", suffix=suffix).filter(
                predicate
            )

        predicate = _into_expr(predicates[0])
        for extra in predicates[1:]:
            predicate = predicate & _into_expr(extra)

        template = self._joined(other, [], [], (), (), suffix)
        expanded = _expand(predicate, template._schema)
        if len(expanded) != 1:
            raise ValueError(
                "a filter predicate must select exactly one expression"
            )
        predicate = expanded[0]
        if not self._height or not other._height:
            return template.filter(predicate)
        if not _row_local(predicate):
            # Aggregates and shape-changing expressions see the entire cross join.
            return self.join(other, how="cross", suffix=suffix).filter(
                predicate
            )

        right_names = list(template._columns)[len(self._columns) :]
        right = dict(zip(right_names, other._columns.values()))
        pairs = _indexed_join_indices(
            predicate, self._columns, right, template._schema
        )
        if pairs is None:
            pairs = _predicate_join_indices(
                predicate,
                self._columns,
                right,
                template._schema,
                self._height,
                other._height,
            )
        left_rows, right_rows = pairs
        return self._joined(other, left_rows, right_rows, (), (), suffix)

    def _export_columns(self) -> dict[str, list[Value]]:
        # Scalar columns are reused until export builds the outer containers.
        return {
            name: (
                [_export_cell(value) for value in values]
                if self._schema[name].startswith(("List(", "Map("))
                or _is_struct(self._schema[name])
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

    def to_numpy(self, *, dtype=None):
        """Copy numeric columns into a (height, width) piko.np array."""
        return piko._np()._export(self.get_columns(), self.shape, dtype)

    def to_dict(
        self, *, as_series: bool = True
    ) -> dict[str, Series] | dict[str, list[Value]]:
        """Return columns as Series or as copied Python lists."""
        if as_series:
            return {name: self.get_column(name) for name in self._columns}
        return {
            name: values.copy()
            for name, values in self._export_columns().items()
        }
