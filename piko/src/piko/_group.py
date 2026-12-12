"""Grouped reductions and reusable time-window aggregation plans."""

from collections import Counter, deque

from piko._eval import _compile_group, _Reader
from piko._execution import (
    _ColumnExpr,
    _expression,
    _ExpressionArg,
    _expressions,
)
from piko._expr import (
    _REDUCTIONS,
    Expr,
    _column,
    _contains_op,
    _ignore_nulls_flag,
    _output_name,
    _quantile_args,
    _QuantileMethod,
    _validate_group_quantiles,
)
from piko._frame import DataFrame, _frame
from piko._schema import (
    _DIRECT_KEY_TYPES,
    Null,
    Scalar,
    UInt32,
    _enumerate_rows,
    _group_rows,
    _name,
    _row_keys,
)
from piko._vector import (
    _partition_inputs,
    _scalar,
    _special,
    evaluate,
)
from piko.selectors import _expand


def _aggregate_groups(
    frame, groups, data, schema, columns, named_columns, window=None
):
    readers: dict[str, _Reader] = {}
    vector_exprs = {}
    value_schema = {
        name: dtype
        for name, dtype in frame._schema.items()
        if name not in schema
    }
    positional = [
        (_output_name(expr), expr)
        for source in _expressions(columns)
        for expr in _expand(source, value_schema)
    ]
    named = []
    for name, value in named_columns.items():
        expanded = _expand(_expression(value), value_schema)
        if len(expanded) != 1:
            raise ValueError(
                f"named aggregation {name!r} must select exactly one expression"
            )
        named.append((_name(name), expanded[0]))
    expressions = (*positional, *named)
    source = frame._columns
    window_columns = None
    if window is not None:
        source = window._columns_for(expressions)
        # Prefix totals pay for their extra column scan when windows overlap.
        if sum(map(len, groups)) > 2 * frame._height:
            window_columns = source

    for name, expr in expressions:
        if name in schema:
            raise ValueError(f"duplicate output column {name!r}")
        _validate_group_quantiles(expr)
        if _special(expr) or (
            not _scalar(expr) and _contains_op(expr, _REDUCTIONS)
        ):
            vector_exprs[name] = expr
            schema[name] = (
                Null  # Preserve output order until evaluation provides the dtype.
            )
        else:
            schema[name], readers[name] = _compile_group(
                expr, frame._schema, window_columns
            )

    for name in schema:
        if name not in data:
            data[name] = []
    inputs = _partition_inputs(vector_exprs.values(), source)
    previous = None
    # A dummy partition only infers types. An actual empty window emits a result.
    for rows in groups if groups else ([],):
        if window is not None and rows == previous:
            # Duplicate timestamps often select the same range of source rows.
            for name, _ in expressions:
                data[name].append(data[name][-1])
            continue
        previous = rows
        if groups:
            for name, read in readers.items():
                data[name].append(read(source, rows))
        if vector_exprs:
            subset = {
                name: [values[i] for i in rows] for name, values in inputs
            }
            for name, expr in vector_exprs.items():
                dtype, values, scalar = evaluate(
                    expr,
                    subset,
                    frame._schema,
                    len(rows),
                    schema_only=not groups,
                    grouped=True,
                )
                if scalar:
                    schema[name] = dtype
                    if groups:
                        data[name].append(values[0])
                else:
                    schema[name] = f"List({dtype})"
                    if groups:
                        data[name].append(tuple(values))
    return _frame(data, schema, len(groups))


class _WindowGroupBy:
    """A window plan can be reused for several grouped aggregations."""

    def __init__(self, frame, groups, data, schema, row_order):
        """Keep the row groups and window keys for repeated aggregations."""
        self._frame = frame
        self._groups = groups
        self._data = data
        self._schema = schema
        self._row_order = row_order
        self._ordered_columns = {}

    def _columns_for(self, expressions):
        if self._row_order is None:
            return self._frame._columns
        # Order each referenced column once, even when a plan is reused.
        # A row count needs no source columns.
        inputs = _partition_inputs(
            (expr for _, expr in expressions), self._frame._columns
        )
        for name, values in inputs:
            if name not in self._ordered_columns:
                self._ordered_columns[name] = [
                    values[i] for i in self._row_order
                ]
        return self._ordered_columns

    def agg(
        self, *columns: _ExpressionArg, **named_columns: _ColumnExpr
    ) -> DataFrame:
        """Evaluate expressions once per time window."""
        return _aggregate_groups(
            self._frame,
            self._groups,
            self._data.copy(),
            self._schema.copy(),
            columns,
            named_columns,
            window=self,
        )


class GroupBy:
    """A grouped dataframe created by `DataFrame.group_by()`."""

    def __init__(
        self, frame: DataFrame, keys: tuple[str, ...], key_data=None
    ) -> None:
        """Store the input frame and its grouping keys for aggregation."""
        self._frame = frame
        self._keys = keys
        self._groups = None
        self._key_data = (
            key_data
            if key_data is not None
            else [frame._key_values(key) for key in keys]
        )

    def agg(
        self, *columns: _ExpressionArg, **named_columns: _ColumnExpr
    ) -> DataFrame:
        """Evaluate expressions and return one row per group in first-seen order.

        The output starts with the grouping columns. Keyword names label
        the remaining columns and must be distinct from the grouping keys.
        Row expressions collect a list of values, and reductions return scalars.
        """
        frame = self._frame
        schema = {
            name: dtype for name, (dtype, _) in zip(self._keys, self._key_data)
        }
        if self._groups is None:
            self._groups = _group_rows(self._key_data, frame._height)
        groups = self._groups

        data = {
            name: [values[rows[0]] for rows in groups]
            for name, (_, values) in zip(self._keys, self._key_data)
        }
        return _aggregate_groups(
            frame, groups, data, schema, columns, named_columns
        )

    def _reduce_columns(self, op: str, *args: Expr | Scalar) -> DataFrame:
        return self.agg(
            *(
                Expr(op, _column(name), *args)
                for name in self._frame._columns
                if name not in self._keys
            )
        )

    def sum(self) -> DataFrame:
        """Sum each non-key column per group, skipping nulls.

        Non-key columns must be numeric, Boolean, or Null.
        """
        return self._reduce_columns("sum")

    def _slice_groups(self, n, tail):
        if type(n) is not int or n < 0:
            raise ValueError("group head/tail requires a non-negative integer")
        n = min(n, self._frame._height)
        groups = {}
        if n:
            keys = _row_keys(self._key_data, self._frame._height)
            for i, key in _enumerate_rows(keys, self._frame._height):
                group = groups.get(key)
                if group is None:
                    group = groups[key] = deque(maxlen=n) if tail else []
                if tail or len(group) < n:
                    group.append(i)
        rows = [i for group in groups.values() for i in group]
        # Group keys lead the output and computed keys replace homonymous inputs.
        columns = {
            name: values
            for name, (_, values) in zip(self._keys, self._key_data)
        }
        schema = {
            name: dtype for name, (dtype, _) in zip(self._keys, self._key_data)
        }
        for name, values in self._frame._columns.items():
            if name not in columns:
                columns[name] = values
                schema[name] = self._frame._schema[name]
        return _frame(columns, schema, self._frame._height)._take(rows)

    def head(self, n=5):
        """Take the first n rows of each group, with key columns first."""
        return self._slice_groups(n, False)

    def tail(self, n=5):
        """Take the last n rows of each group, with key columns first."""
        return self._slice_groups(n, True)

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
        name = _name("len" if name is None else name)
        if name in self._keys:
            raise ValueError(f"duplicate output column {name!r}")
        keys = _row_keys(self._key_data, self._frame._height)
        if len(self._keys) == 1 and self._key_data[0][0] in _DIRECT_KEY_TYPES:
            counts = Counter(keys)
            data = {self._keys[0]: list(counts)}
        else:
            counts = {}
            first = []
            for i, key in _enumerate_rows(keys, self._frame._height):
                if key not in counts:
                    first.append(i)
                    counts[key] = 0
                counts[key] += 1
            data = {
                key: [values[i] for i in first]
                for key, (_, values) in zip(self._keys, self._key_data)
            }
        schema = {
            key: dtype for key, (dtype, _) in zip(self._keys, self._key_data)
        }
        data[name], schema[name] = list(counts.values()), UInt32
        return _frame(data, schema, len(counts))
