"""Eager dataframes and grouped operations."""

from datetime import datetime, timedelta
from itertools import repeat, zip_longest
from math import isnan

# Monty exposes iterable and iterator types through typing.
from typing import Iterable, Iterator, Literal, cast  # noqa: UP035

from piko import _reshape, _time
from piko._equality import _equal_columns
from piko._eval import (
    _compile_group,
    _eager_column,
    _filter_indices,
    _Reader,
)
from piko._expr import (
    _REDUCTIONS,
    _UNSET,
    Expr,
    _column,
    _contains_op,
    _ddof_arg,
    _ignore_nulls_flag,
    _into_expr,
    _output_name,
    _quantile_args,
    _QuantileMethod,
    _Quantiles,
    _validate_group_quantiles,
    max_horizontal,
    mean_horizontal,
    min_horizontal,
    sum_horizontal,
)
from piko._expr import len as row_count
from piko._join import (
    JoinHow,
    JoinOrder,
    JoinValidation,
    _asof_indices,
    _asof_tolerance,
    _join_indices,
    _join_keys,
    _predicate_join_indices,
    _range_join_indices,
)
from piko._order import _extreme_indices, _sort_indices
from piko._positions import (
    _gather_positions,
    _gather_values,
    _position,
    _stride,
)
from piko._schema import (
    _DTYPES,
    _NUMERIC_TYPES,
    Boolean,
    Cell,
    Columns,
    Datetime,
    Float64,
    Int64,
    Null,
    Scalar,
    Value,
    _check_int,
    _datetime_key,
    _export_cell,
    _input_column,
    _is_struct,
    _key_scalar,
    _KeyScalar,
    _name,
    _promote_cell,
    _relaxed_type,
    _row_key,
    _RowKey,
    _scalar_type,
    _valid_dtype,
)
from piko._series import (
    Series,
    _broadcast_arithmetic,
    _indices,
    _mask_indices,
    _series,
)
from piko._stats import _distinct_mask
from piko._vector import (
    _broadcast,
    _groups,
    _partition_inputs,
    _row_local,
    _scalar,
    _special,
    evaluate,
)
from piko.selectors import _expand
from piko.selectors import all as all_columns

_DISPLAY_TYPES = {
    "Boolean": "bool",
    "Int64": "i64",
    "Float64": "f64",
    "String": "str",
    "Null": "null",
}


_ColumnExpr = str | Expr
_ExpressionArg = _ColumnExpr | list[_ColumnExpr] | tuple[_ColumnExpr, ...]
_ProjectionColumn = _ColumnExpr | Series
_ProjectionArg = (
    _ProjectionColumn | list[_ProjectionColumn] | tuple[_ProjectionColumn, ...]
)


_Predicate = (
    str | Expr | Series | bool | list[bool | None] | tuple[bool | None, ...]
)
_PredicateArg = (
    _Predicate
    | list[str | Expr | Series | bool]
    | tuple[str | Expr | Series | bool, ...]
)
_SchemaEntry = str | tuple[str, str | None]
_FrameSchema = (
    dict[str, str | None] | list[_SchemaEntry] | tuple[_SchemaEntry, ...]
)


def _expression(value: object) -> Expr:
    if isinstance(value, str):
        return _column(value)
    if isinstance(value, Expr):
        return value
    raise TypeError("expected a column name or Piko expression")


def _expressions(
    args: tuple[_ExpressionArg, ...],
    named: dict[str, Expr | Scalar] | None = None,
) -> tuple[Expr, ...]:
    single = args[0] if len(args) == 1 else None
    positional = single if isinstance(single, (list, tuple)) else args
    expressions = tuple(_expression(item) for item in positional)
    if named:
        expressions += tuple(
            _into_expr(value).alias(name) for name, value in named.items()
        )
    return expressions


def _projection_inputs(args, named):
    # A materialized column must match the output height. It is not a literal.
    positional = (
        args[0]
        if len(args) == 1 and isinstance(args[0], (list, tuple))
        else args
    )
    inputs = [
        value if isinstance(value, Series) else _expression(value)
        for value in positional
    ]
    inputs.extend(
        value.alias(name)
        if isinstance(value, Series)
        else _into_expr(value).alias(name)
        for name, value in named.items()
    )
    return tuple(inputs)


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


def _constructor_schema(schema):
    if schema is None:
        return {}
    if isinstance(schema, dict):
        entries = schema.items()
    elif isinstance(schema, (list, tuple)):
        entries = (
            (item, None) if isinstance(item, str) else item for item in schema
        )
    else:
        raise TypeError(
            "schema must be a dict or a sequence of column definitions"
        )

    dtypes = {}
    for pair in entries:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise TypeError(
                "schema entries must be names or (name, dtype) pairs"
            )
        name, dtype = pair
        _name(name)
        if name in dtypes:
            raise ValueError(f"duplicate column {name!r}")
        if dtype is not None and not _valid_dtype(dtype):
            raise ValueError(f"unknown type {dtype!r} for column {name!r}")
        dtypes[name] = dtype
    return dtypes


def _constructor_sequence(values, label):
    if isinstance(values, (list, tuple, range)):
        return values
    if isinstance(values, (str, bytes, dict, set, frozenset)):
        raise TypeError(f"{label} must be an ordered iterable of values")
    try:
        source = iter(values)
    except TypeError as error:
        raise TypeError(
            f"{label} must be an ordered iterable of values"
        ) from error
    # Inference revisits the values. Consume a one-shot iterator just once.
    return list(source)


def _constructor_names(names, width):
    if not names:
        return [f"column_{i}" for i in range(width)]
    if len(names) != width:
        raise ValueError("schema width must match the number of columns")
    return names


def _constructor_columns(data, names, orient, *, match_names):
    if data is None:
        data = {}
    if isinstance(data, dict):
        for name in data:
            _name(name)
        if not data:
            return {name: [] for name in names}, 0
        if not names:
            return data, 0
        _constructor_names(names, len(data))
        if all(name in data for name in names):
            return {name: data[name] for name in names}, 0
        if match_names:
            raise ValueError("schema names must match the data dictionary")
        return dict(zip(names, data.values())), 0

    data = (
        (data,)
        if isinstance(data, Series)
        else _constructor_sequence(data, "DataFrame data")
    )
    if not data:
        return {name: [] for name in names}, 0
    if all(isinstance(series, Series) for series in data):
        names = (
            _constructor_names(names, len(data))
            if names
            else [
                series.name or f"column_{i}" for i, series in enumerate(data)
            ]
        )
        if len(set(names)) != len(names):
            raise ValueError("duplicate column names in Series input")
        return dict(zip(names, data)), 0

    # With a schema, infer rows only when the column layout cannot fit it.
    if orient is None and names and len(data) != len(names):
        orient = "row"
    if orient != "row":
        return dict(zip(_constructor_names(names, len(data)), data)), 0

    rows = iter(data)
    first = _constructor_sequence(next(rows), "row 0")
    width = len(first)
    names = _constructor_names(names, width)
    columns = {name: [value] for name, value in zip(names, first)}
    for i, row in enumerate(rows, 1):
        label = f"row {i}"
        values = _constructor_sequence(row, label)
        if len(values) != width:
            raise ValueError(
                f"{label} has length {len(values)}, expected {width}"
            )
        for column, value in zip(columns.values(), values):
            column.append(value)
    return columns, len(data)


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
            if not _valid_dtype(dtype):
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
        dtypes[name], columns[name] = _input_column(
            name, values, dtypes.get(name)
        )
    return _frame(columns, dtypes, len(records))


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
    items: Iterable[DataFrame], *, extend: bool
) -> DataFrame:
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
    items: Iterable[DataFrame] | Iterable[Series] | None = None,
    *,
    how: _ConcatHow = "vertical",
    frames: Iterable[DataFrame] | Iterable[Series] | None = None,
) -> DataFrame | Series:
    """Stack or align a non-empty iterable of DataFrames or Series."""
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
                columns[name].extend(
                    _promote_cell(value, dtype) for value in values
                )
    return _frame(columns, schema, height)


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
        return self._height

    def _arith(self, op, other, *, reverse=False):
        if not isinstance(other, DataFrame):
            if isinstance(other, Series):
                values = _broadcast_arithmetic(other, self._height)
                right_type = other.dtype
            else:
                try:
                    right_type = _scalar_type(other)
                except TypeError:
                    return NotImplemented
                values = None
            columns: Columns = {}
            schema: dict[str, str] = {}
            for name, column in self._columns.items():
                # Scalar iterators are consumed separately by each column.
                operand = (
                    values
                    if isinstance(other, Series)
                    else repeat(other, self._height)
                )
                left_type = self._schema[name]
                if reverse:
                    schema[name], columns[name] = _eager_column(
                        op, operand, right_type, column, left_type
                    )
                else:
                    schema[name], columns[name] = _eager_column(
                        op, column, left_type, operand, right_type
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
            result.extend([None] * (height - len(result)))
            schema[name], columns[name] = dtype, result
        return _frame(columns, schema, height)

    def __add__(self, other):
        return self._arith("add", other)

    def __radd__(self, other):
        return self._arith("add", other, reverse=True)

    def __sub__(self, other):
        return self._arith("sub", other)

    def __rsub__(self, other):
        return self._arith("sub", other, reverse=True)

    def __mul__(self, other):
        return self._arith("mul", other)

    def __rmul__(self, other):
        return self._arith("mul", other, reverse=True)

    def __truediv__(self, other):
        return self._arith("div", other)

    def __rtruediv__(self, other):
        return self._arith("div", other, reverse=True)

    def __floordiv__(self, other):
        return self._arith("floordiv", other)

    def __rfloordiv__(self, other):
        return self._arith("floordiv", other, reverse=True)

    def __mod__(self, other):
        return self._arith("mod", other)

    def __rmod__(self, other):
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
                        expr, self._columns, self._schema, self._height
                    )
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

    def select(
        self, *columns: _ProjectionArg, **named_columns: Expr | Series | Scalar
    ) -> DataFrame:
        """Return the requested columns or expressions in the order given.

        Pass column names or expressions individually or as a list or tuple.
        An empty selection produces a frame with no rows or columns.
        """
        expressions = _projection_inputs(columns, named_columns)
        if not expressions:
            return DataFrame({})
        return self._project(expressions, {}, {})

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
        types = (Int64, Float64) if op == "quantile" else _NUMERIC_TYPES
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
        return self._numeric_summary("sum")

    def mean(self) -> DataFrame:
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
        return self._reduce_columns("count")

    def null_count(self) -> DataFrame:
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

    def with_columns(
        self, *columns: _ProjectionArg, **named_columns: Expr | Series | Scalar
    ) -> DataFrame:
        """Add or replace columns, with keyword arguments naming their results.

        Every expression in a single call reads from the original frame.
        """
        return self._project(
            _projection_inputs(columns, named_columns),
            self._columns.copy(),
            self._schema.copy(),
            height=self._height,
        )

    def _take(self, rows: list[int] | range) -> DataFrame:
        """Gather rows in the given index order while retaining the schema."""
        columns = {
            name: [values[i] for i in rows]
            for name, values in self._columns.items()
        }
        return _frame(columns, self._schema, len(rows))

    def _slice_rows(self, rows: slice) -> DataFrame:
        columns = {
            name: values[rows] for name, values in self._columns.items()
        }
        # A zero-column frame can still have rows.
        return _frame(columns, self._schema, len(range(self._height)[rows]))

    def filter(
        self, *predicates: _PredicateArg, **constraints: Scalar
    ) -> DataFrame:
        """Keep rows where every predicate is true in the original frame."""
        tests = []
        for predicate in predicates:
            if isinstance(predicate, (list, tuple)) and any(
                isinstance(value, (str, Expr, Series)) for value in predicate
            ):
                tests.extend(predicate)
            else:
                tests.append(predicate)
        tests.extend(
            _column(name).eq(value) for name, value in constraints.items()
        )
        if not tests:
            return self._take(range(self._height))

        rows = self._predicate_indices(tests[0])
        for predicate in tests[1:]:
            # Evaluate all predicates against the input, including aggregates.
            keep = set(self._predicate_indices(predicate))
            rows = [row for row in rows if row in keep]
        return self._take(rows)

    def _predicate_indices(self, predicate):
        if isinstance(predicate, str):
            predicate = _column(predicate)
        if isinstance(predicate, (Series, list, tuple)):
            return _mask_indices(predicate, self._height)
        if isinstance(predicate, bool):
            return range(self._height) if predicate else []
        if not isinstance(predicate, Expr):
            raise TypeError("filter expects a Piko expression or Boolean mask")
        expanded = _expand(predicate, self._schema)
        if len(expanded) != 1:
            raise ValueError(
                "a filter predicate must select exactly one expression"
            )
        predicate = expanded[0]
        if _special(predicate) or _contains_op(predicate, _REDUCTIONS):
            dtype, values, scalar = evaluate(
                predicate, self._columns, self._schema, self._height
            )
            if dtype not in (Boolean, Null):
                raise TypeError("filter expects a Boolean expression")
            mask = _broadcast(values, scalar or len(values) == 1, self._height)
            return [i for i, keep in enumerate(mask) if keep is True]
        return _filter_indices(
            predicate, self._columns, self._schema, self._height
        )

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

    def sort(
        self,
        by: _ExpressionArg,
        *more_by: _ColumnExpr,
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
        rows = _sort_indices(
            list(range(self._height)),
            self._sort_keys(columns),
            descending,
            nulls_last,
        )
        return self._take(rows)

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

    def head(self, n: int = 5) -> DataFrame:
        """Return up to the first `n` rows, where `n` is a non-negative integer."""
        if type(n) is not int or n < 0:
            raise ValueError("head expects a non-negative integer")
        return self._slice_rows(slice(0, min(n, self._height)))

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
        if type(n) is not int:
            raise TypeError("tail requires integer n")
        return self.slice(-n) if n else self.head(0)

    def with_row_index(self, name="index", offset=0):
        _name(name)
        if name in self._schema:
            raise ValueError(f"duplicate output column {name!r}")
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a non-negative integer")
        _check_int(offset + max(0, self._height - 1))
        return _frame(
            {
                name: list(range(offset, offset + self._height)),
                **self._columns,
            },
            {name: Int64, **self._schema},
            self._height,
        )

    def iter_rows(
        self, *, named: bool = False
    ) -> Iterator[tuple[Value, ...] | dict[str, Value]]:
        """Export each row on demand as a tuple or a named dictionary."""
        indices = range(self._height)
        # Map stays lazy on Monty, where a generator expression is eager.
        if named:
            items = tuple(self._columns.items())

            def export_named(row: int) -> dict[str, Value]:
                return {
                    name: _export_cell(values[row]) for name, values in items
                }

            return map(export_named, indices)

        columns = tuple(self._columns.values())

        def export_row(row: int) -> tuple[Value, ...]:
            return tuple(_export_cell(values[row]) for values in columns)

        return map(export_row, indices)

    def drop_nulls(self, subset=None):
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
            self._schema[name] not in (Int64, Float64, Null) for name in names
        ):
            raise TypeError("drop_nans requires numeric or Null columns")
        columns = [
            self._columns[name]
            for name in names
            if self._schema[name] == Float64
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
        if matches_supertype and value_type in (Int64, Float64):
            types = (Int64, Float64, Null)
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
        if Float64 not in self._schema.values():
            return _frame(self._columns, self._schema, self._height)
        return self.with_columns(
            [
                _column(name).fill_nan(value)
                for name, dtype in self._schema.items()
                if dtype == Float64
            ]
        )

    def explode(
        self, columns, *more_columns, empty_as_null=False, keep_nulls=True
    ):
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

    def _row_mask(self, op: str) -> Series:
        columns = list(self._columns.values())
        keys = [_row_key(columns, row) for row in range(self._height)]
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
        columns = list(self._columns.values())
        return len({_row_key(columns, row) for row in range(self._height)})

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
        keys = [self._columns[name] for name in names]
        groups = _groups(keys, self._height)
        frame = self if include_key else self.drop(*names)
        if as_dict:

            def export_key(value):
                if isinstance(value, datetime):
                    return _datetime_key(value)
                return _export_cell(value)

            return {
                tuple(
                    export_key(column[rows[0]]) for column in keys
                ): frame._take(rows)
                for rows in groups.values()
            }
        return [frame._take(rows) for rows in groups.values()]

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
        """Join two frames on equally typed key columns or expressions.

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
            return _frame(columns, result._schema, self._height * other._height)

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
            if left_type != right_type:
                key = (
                    repr(left_key)
                    if left_key == right_key
                    else f"{left_key!r} and {right_key!r}"
                )
                raise TypeError(
                    f"join key {key} has types {left_type} and {right_type}"
                )
            left_columns.append(left)
            right_columns.append(right)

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
        if how in ("semi", "anti"):
            return self._take(left_rows)
        result = self._joined(
            other,
            left_rows,
            right_rows,
            (),
            right_names if merge_keys else (),
            suffix,
        )
        if how == "full" and merge_keys:
            # The output owns these columns. Only right-only rows lack a left key.
            for left_name, values in zip(left_names, right_columns):
                column = result._columns[left_name]
                for i, (left_row, right_row) in enumerate(
                    zip(left_rows, right_rows)
                ):
                    if left_row is None:
                        column[i] = values[right_row]
        return result

    def _joined(
        self, other, left_rows, right_rows, omit_left, omit_right, suffix
    ):
        columns = {}
        schema = {}
        for source, indices, omitted in (
            (self, left_rows, omit_left),
            (other, right_rows, omit_right),
        ):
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
                columns[output] = [
                    values[i] if i is not None else None for i in indices
                ]
                schema[output] = source._schema[name]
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
            "Int64",
            "Float64",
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
            [self._columns[n] for n in left_by],
            [other._columns[n] for n in right_by],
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
    ) -> GroupBy:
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
        if dtype not in ("Date", "Datetime", "Int64"):
            raise TypeError(
                "upsample requires a Date, Datetime, or Int64 index"
            )
        interval = _time._window_interval(
            every, dtype, positive=True, stride=True
        )
        names = () if group_by is None else _join_keys(group_by)
        if names:
            self._keys(names)
        axis = self._columns[time_column]
        groups = _groups([self._columns[name] for name in names], self._height)
        columns: Columns = {name: [] for name in self._columns}
        height = 0
        for rows in groups.values():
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
    ) -> _WindowGroupBy:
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
    ) -> _WindowGroupBy:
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
        if dtype not in ("Date", "Datetime", "Int64"):
            raise TypeError(
                "window index must have type Date, Datetime, or Int64"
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
            partitions = _groups(
                [values for _, values in key_data], self._height
            ).values()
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
                    _check_int(label) if dtype == "Int64" else label
                )
                if include_boundaries:
                    if dtype == "Date":
                        lower, upper = (
                            _time._midnight(lower),
                            _time._midnight(upper),
                        )
                    elif dtype == "Int64":
                        lower, upper = _check_int(lower), _check_int(upper)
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
        return _WindowGroupBy(frame, groups, data, schema, row_order)

    def get_column(self, name: str) -> Series:
        """Return a named column as a Series."""
        self._keys((name,))
        return _series(name, self._schema[name], self._columns[name])

    def get_columns(self) -> list[Series]:
        return [self.get_column(name) for name in self._columns]

    def iter_columns(self) -> Iterator[Series]:
        return iter(self.get_column(name) for name in self._columns)

    def get_column_index(self, name: str) -> int:
        self._keys((name,))
        return list(self._columns).index(name)

    def to_series(self, index: int = 0) -> Series:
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
            if dtype != Int64:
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
            if key.dtype == Int64:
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
        from piko._io import write_csv

        return write_csv(self, file, include_header, separator)

    def write_json(self, file=None):
        from piko._io import write_json

        return write_json(self, file)

    def write_ndjson(self, file=None):
        """Write one JSON record per line, or return the text when no file is supplied."""
        from piko._io import write_ndjson

        return write_ndjson(self, file)

    def cast(self, dtypes, *, strict=True):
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
        pairs = _range_join_indices(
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
                if self._schema[name].startswith("List(")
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
    for rows in groups:
        for name, read in readers.items():
            data[name].append(read(source, rows))
    if vector_exprs:
        inputs = _partition_inputs(vector_exprs.values(), source)
        # A real empty window emits a result. A dummy partition only infers types.
        for rows in groups if groups else ([],):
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
        groups: dict[_KeyScalar | _RowKey, list[int]] = {}
        keys = [values for _, values in self._key_data]
        key_dtype = schema[self._keys[0]] if len(keys) == 1 else None
        if key_dtype in _DTYPES:
            # Ordinary scalar keys can bypass NaN and datetime normalization.
            normalize = key_dtype in (Float64, Datetime)
            for i, value in enumerate(cast("list[Scalar]", keys[0])):
                key = _key_scalar(value) if normalize else value
                group = groups.get(key)
                if group is None:
                    groups[key] = [i]
                else:
                    group.append(i)
        else:
            for i in range(frame._height):
                groups.setdefault(_row_key(keys, i), []).append(i)

        data = {
            name: [values[rows[0]] for rows in groups.values()]
            for name, values in zip(self._keys, keys)
        }
        return _aggregate_groups(
            frame, list(groups.values()), data, schema, columns, named_columns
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
        return self._reduce_columns("sum")

    def _slice_groups(self, n, tail):
        if type(n) is not int or n < 0:
            raise ValueError("group head/tail requires a non-negative integer")
        groups = _groups(
            [values for _, values in self._key_data], self._frame._height
        )
        rows = [
            i
            for group in groups.values()
            for i in (group[-n:] if tail and n else group[:n])
        ]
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
        return self._slice_groups(n, False)

    def tail(self, n=5):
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
        return self.agg(row_count().alias("len" if name is None else name))
