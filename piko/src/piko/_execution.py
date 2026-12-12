"""Frame operations shared by direct eager calls and deferred query steps."""

from itertools import compress

import piko
from piko._eval import _filter_indices
from piko._expr import _REDUCTIONS, Expr, _column, _contains_op, _into_expr
from piko._order import _first_indices, _sort_indices, _sort_passes
from piko._schema import Scalar, _validate_filter_dtype
from piko._series import Series, _filter_mask, _is_array
from piko._vector import _broadcast, _special, evaluate
from piko.selectors import _expand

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
    for name, value in named.items():
        if _is_array(value):
            inputs.append(Series(name, value))
        elif isinstance(value, Series):
            inputs.append(value.alias(name))
        else:
            inputs.append(_into_expr(value).alias(name))
    return tuple(inputs)


def _project(
    frame, args, named, *, extend=False, schema_only=False, shift_history=None
):
    expressions = _projection_inputs(args, named)
    if not extend and not expressions:
        return piko.DataFrame({})
    return frame._project(
        expressions,
        frame._columns.copy() if extend else {},
        frame._schema.copy() if extend else {},
        height=0 if schema_only else frame._height if extend else None,
        schema_only=schema_only,
        shift_history=shift_history,
    )


def select(
    self: piko.DataFrame,
    *columns: _ProjectionArg,
    **named_columns: Expr | Series | Scalar,
) -> piko.DataFrame:
    """Return the requested columns or expressions in the order given.

    Pass column names or expressions individually or as a list or tuple.
    An empty selection produces a frame with no rows or columns.
    """
    return _project(self, columns, named_columns)


def with_columns(
    self: piko.DataFrame,
    *columns: _ProjectionArg,
    **named_columns: Expr | Series | Scalar,
) -> piko.DataFrame:
    """Add or replace columns, with keyword arguments naming their results.

    Every expression in a single call reads from the original frame.
    """
    return _project(self, columns, named_columns, extend=True)


def filter(
    self: piko.DataFrame, *predicates: _PredicateArg, **constraints: Scalar
) -> piko.DataFrame:
    """Keep rows where every predicate is true in the original frame."""
    tests = []
    for predicate in predicates:
        if _is_array(predicate):
            predicate = Series(predicate)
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
        return self._clone()
    if len(tests) == 1 and isinstance(tests[0], (Series, list, tuple)):
        mask = _filter_mask(tests[0], self._height)
        if len(mask) == 1:
            return self._clone() if mask[0] else self.head(0)
        kept = mask.count(True)
        if kept == self._height:
            return self._clone()
        columns = {
            name: list(compress(values, mask))
            for name, values in self._columns.items()
        }
        from piko._frame import _frame

        return _frame(columns, self._schema, kept)

    rows = _predicate_indices(self, tests[0])
    for predicate in tests[1:]:
        # Evaluate all predicates against the input, including aggregates.
        keep = set(_predicate_indices(self, predicate))
        rows = [row for row in rows if row in keep]
    # Filter indices are unique and in input order.
    return self._clone() if len(rows) == self._height else self._take(rows)


def _predicate_indices(self: piko.DataFrame, predicate):
    if isinstance(predicate, str):
        predicate = _column(predicate)
    if isinstance(predicate, (Series, list, tuple)):
        mask = _filter_mask(predicate, self._height)
        if len(mask) == 1:
            return range(self._height) if mask[0] else []
        return list(compress(range(self._height), mask))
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
        _validate_filter_dtype(dtype)
        mask = _broadcast(values, scalar or len(values) == 1, self._height)
        return [i for i, keep in enumerate(mask) if keep is True]
    return _filter_indices(
        predicate, self._columns, self._schema, self._height
    )


def sort(
    self: piko.DataFrame,
    by: _ExpressionArg,
    *more_by: _ColumnExpr,
    descending: bool | list[bool] | tuple[bool, ...] = False,
    nulls_last: bool | list[bool] | tuple[bool, ...] = False,
    maintain_order: bool = False,
) -> piko.DataFrame:
    """Sort by the given column names, with the first name as the primary key.

    The sort is stable. Direction and null placement can vary by key.
    """
    keys = _sort_inputs(self, by, more_by, maintain_order)
    return self._take(
        _sort_indices(list(range(self._height)), keys, descending, nulls_last)
    )


def _sort_prefix(
    frame,
    k,
    by,
    *more_by,
    descending=False,
    nulls_last=False,
    maintain_order=False,
):
    keys = _sort_inputs(frame, by, more_by, maintain_order)
    passes = _sort_passes(keys, descending, nulls_last)
    return frame._take(_first_indices(frame._height, passes, k))


def _sort_inputs(frame, by, more_by, maintain_order):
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
    return frame._sort_keys(columns)


def head(self: piko.DataFrame, n: int = 5) -> piko.DataFrame:
    """Return up to the first `n` rows, where `n` is a non-negative integer."""
    if type(n) is not int or n < 0:
        raise ValueError("head expects a non-negative integer")
    if n >= self._height:
        return self._clone()
    return self._slice_rows(slice(0, n))


def _schema_arg(value, *, mask=False):
    """Match materialized inputs to the empty frame used for schema checks."""
    if isinstance(value, Series):
        return Series(value.name, [], dtype=value.dtype)
    if isinstance(value, (tuple, list)):
        if mask and all(v is None or type(v) is bool for v in value):
            return []
        return tuple(_schema_arg(v) for v in value)
    if isinstance(value, Expr) and _contains_op(value, ("materialized",)):
        if value._op == "materialized":
            return Expr("materialized", value._args[0], value._args[1], [])
        return Expr(
            value._op,
            *(
                _schema_arg(arg) if isinstance(arg, Expr) else arg
                for arg in value._args
            ),
        )
    return value


def execute(frame, steps, *, schema_only=False):
    """Run a materialized plan or batch, preserving operation order."""
    for operation, args, kwargs in steps:
        if schema_only and operation not in ("select", "with_columns", "agg"):
            args = tuple(
                _schema_arg(arg, mask=operation == "filter") for arg in args
            )
            kwargs = {key: _schema_arg(arg) for key, arg in kwargs.items()}
        if operation == "join":
            frame = frame.join(args[0]._collect(schema_only), **kwargs)
        elif schema_only and operation in ("select", "with_columns"):
            frame = _project(
                frame,
                args,
                kwargs,
                extend=operation == "with_columns",
                schema_only=True,
            )
        else:
            frame = getattr(frame, operation)(*args, **kwargs)
    return frame
