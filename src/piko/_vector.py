"""Evaluate expressions with scalar, row, partition, or filtered cardinality."""

from math import isnan

from piko._eval import (
    _compile,
    _compile_column,
    _evaluate_column,
    _extra_reduce,
)
from piko._expr import (
    _DISTINCT_MASKS,
    _ELEMENT_COLUMN,
    _EXTRA_REDUCTIONS,
    _HORIZONTAL,
    _REDUCTIONS,
    _ROLLING,
    Expr,
    _column,
    _contains_op,
    _output_name,
    _validate_group_quantiles,
    lit,
)
from piko._interpolate import _interpolate_values
from piko._order import (
    _changes,
    _extreme_indices,
    _grouped_lag,
    _ordered,
    _sort_passes,
    _sort_rows,
)
from piko._positions import _gather_positions, _gather_values
from piko._schema import (
    _FLOATS,
    _INTEGERS,
    _NUMBERS,
    _check_int,
    _column_keys,
    _group_rows,
    _is_list,
    _list_contains,
    _literal_operand,
    _signed_target,
    _signed_values,
    _validate_filter_dtype,
)
from piko._stats import _column_distinct_mask, _value_counts
from piko._values import _elementwise, _replace_values, _replacement_sequence

_ORDERED = (
    "shift",
    "cum_sum",
    *_ROLLING,
    "rank",
    "sort",
    "arg_sort",
    "sort_values",
    "fill_strategy",
)
_CHANGES = ("diff", "pct_change")
_GATHER = ("gather", "get", "gather_every")
_EXTREME = ("extreme_values", "extreme_by")
_FILTERED = ("filter_values", "drop_nulls", "drop_nans")
_ELEMENTWISE = (
    *_HORIZONTAL,
    "coalesce",
    "concat_list",
    "struct_pack",
    "struct_field",
    "when",
    "cast",
    "fill_null",
    "fill_nan",
    "is_nan",
    "is_in",
    "is_between",
    "round",
    "abs",
    "clip",
)
_FULL_INPUT = (
    *_REDUCTIONS,
    *_DISTINCT_MASKS,
    *_ORDERED,
    *_CHANGES,
    *_GATHER,
    *_EXTREME,
    *_FILTERED,
    "materialized",
    "over",
    "interpolate",
    "interpolate_by",
    "value_counts",
    "replace",
    "is_in",
)


def _row_local(expr):
    """Whether evaluation can use a slice without changing the result."""
    return not _contains_op(expr, _FULL_INPUT)


def _special(expr):
    op = expr._op
    return (
        op in _EXTRA_REDUCTIONS
        # A reduction over a broadcast aggregate needs the inner column first.
        or (
            op in _REDUCTIONS
            and expr._args
            and _contains_op(expr._args[0], _REDUCTIONS)
        )
        or op in _DISTINCT_MASKS
        or op
        in ("materialized", "value_counts", "interpolate", "interpolate_by")
        or op in _ORDERED
        or op in _CHANGES
        or op in _GATHER
        or op in _EXTREME
        or op in _ELEMENTWISE
        or op in (*_FILTERED, "over", "replace")
        or op.startswith(("str_", "dt_", "list_"))
        or any(_special(arg) for arg in expr._args if isinstance(arg, Expr))
    )


def _scalar(expr):
    if expr._op in _REDUCTIONS or expr._op == "get":
        return True
    if expr._op == "list_eval":
        source, (body, inherited) = expr._args
        return _scalar(source) and not any(
            name != _ELEMENT_COLUMN and name not in inherited
            for name in _referenced_columns((body,))
        )
    if expr._op in (
        "col",
        "materialized",
        "over",
        *_FILTERED,
        *_ORDERED,
        *_CHANGES,
        *_EXTREME,
        "gather",
        "gather_every",
    ):
        return False
    return all(_scalar(arg) for arg in expr._args if isinstance(arg, Expr))


def _broadcast(values, scalar, height):
    if scalar:
        return values * height
    if len(values) != height:
        raise ValueError("expression length does not match the output height")
    return values


def _referenced_columns(expressions):
    """Find explicit column names, including those captured by list bodies."""
    pending = list(expressions)
    selected = {}
    while pending:
        expr = pending.pop()
        if expr._op == "col":
            selected[expr._args[0]] = None
        elif expr._op == "selector" and expr._args[0] == "names":
            selected.update((name, None) for name in expr._args[1:])
        else:
            if expr._op == "list_eval":
                pending.append(expr._args[1][0])
            pending.extend(arg for arg in expr._args if isinstance(arg, Expr))
    return tuple(selected)


def _partition_inputs(expressions, columns):
    """Find the outer columns needed by already expanded partition expressions."""
    return tuple(
        (name, columns[name])
        for name in _referenced_columns(expressions)
        if name in columns
    )


def _bind_list_values(expr, bindings):
    if not bindings:
        return expr
    if expr._op == "col":
        return bindings.get(expr._args[0], expr)
    if expr._op == "list_eval":
        source, (body, inherited) = expr._args
        # Expand nested selectors only after the nested element type is known.
        return Expr(
            "list_eval",
            _bind_list_values(source, bindings),
            (body, {**inherited, **bindings}),
        )
    return Expr(
        expr._op,
        *(
            _bind_list_values(arg, bindings) if isinstance(arg, Expr) else arg
            for arg in expr._args
        ),
    )


def _list_eval(
    body, inherited, source, columns, schema, height, *, schema_only
):
    from piko.selectors import _expand

    dtype, values, scalar_source = source
    if not _is_list(dtype):
        raise TypeError("list.eval requires list values")
    inner_schema = {_ELEMENT_COLUMN: dtype[5:-1]}
    expanded = _expand(body, inner_schema)
    if len(expanded) != 1:
        raise ValueError("list.eval must produce exactly one expression")
    expr = expanded[0]
    names = _referenced_columns((expr,))
    captures = {
        name: (schema[name], columns[name])
        for name in names
        if name != _ELEMENT_COLUMN and name in columns
    }
    constants = {
        name: inherited[name]
        for name in names
        if name in inherited and name not in captures
    }
    scalar = scalar_source and not captures
    if scalar_source and captures:
        values = _broadcast(values, True, height)
    if not schema_only and any(
        len(data) != len(values) for _, data in captures.values()
    ):
        raise ValueError(
            "list.eval column references must match the source length"
        )

    if (
        not schema_only
        and not captures
        and not constants
        and not _special(expr)
    ):
        # Each list supplies a new batch with the same element schema.
        if _scalar(expr) and _contains_op(expr, _REDUCTIONS):
            dtype, read = _compile(expr, inner_schema, grouped=True)
            result = [
                None
                if v is None
                else (read({_ELEMENT_COLUMN: v}, range(len(v))),)
                for v in values
            ]
            return f"List({dtype})", result, scalar
        if not _contains_op(expr, _REDUCTIONS) and not _scalar(expr):
            dtype, project = _compile_column(expr, inner_schema)
            result = [
                None
                if v is None
                else tuple(project({_ELEMENT_COLUMN: v}, len(v)))
                for v in values
            ]
            return f"List({dtype})", result, scalar

    placeholders = {
        name: Expr("lit", None, dtype).alias(name)
        for name, (dtype, _) in captures.items()
    }
    output, _, _ = evaluate(
        _bind_list_values(expr, {**constants, **placeholders}),
        {_ELEMENT_COLUMN: []},
        inner_schema,
        0,
        schema_only=True,
    )
    output = f"List({output})"
    if schema_only:
        return output, [], scalar

    selects_one = bool(captures or constants) or _contains_op(
        expr, (*_REDUCTIONS, "get")
    )
    bound = _bind_list_values(expr, constants)
    result = []
    for row, value in enumerate(values):
        if value is None:
            result.append(None)
            continue
        # Bind one typed scalar from the containing row, even for an empty list.
        instance = bound
        if captures:
            instance = _bind_list_values(
                bound,
                {
                    name: Expr("lit", data[row], dtype).alias(name)
                    for name, (dtype, data) in captures.items()
                },
            )
        _, items, item_scalar = evaluate(
            instance,
            {_ELEMENT_COLUMN: list(value)},
            inner_schema,
            len(value),
        )
        # Simple literals fill the list. Row references and reductions can stay scalar.
        if item_scalar and not selects_one:
            items = items * len(value)
        result.append(tuple(items))
    return output, result, scalar


def _membership_types(value, other):
    if (
        value == other
        or "Null" in (value, other)
        or (value in _NUMBERS and other in _NUMBERS)
    ):
        return True
    return (
        _is_list(value)
        and _is_list(other)
        and _membership_types(value[5:-1], other[5:-1])
    )


def _membership(source, domain, nulls_equal):
    dtype, values, scalar = source
    other, choices, other_scalar = domain
    if _is_list(other) and _membership_types(dtype, other[5:-1]):
        # A list column supplies a membership set per row. A scalar list
        # supplies the same set to every value.
        if not other_scalar:
            values = _broadcast(values, scalar, len(choices))
            result = []
            for value, row in zip(values, choices):
                if row is None or (value is None and not nulls_equal):
                    result.append(None)
                else:
                    result.append(_list_contains(other[5:-1], row, value))
            return "Boolean", result, False
        if choices and choices[0] is None:
            return "Boolean", [None] * len(values), scalar
        choices = choices[0] if choices else []
        other = other[5:-1]
    elif not _membership_types(dtype, other):
        raise TypeError(f"is_in cannot check {dtype} values in {other} data")
    keys = set(_column_keys(other, choices))
    return (
        "Boolean",
        [
            None if key is None and not nulls_equal else key in keys
            for key in _column_keys(dtype, values)
        ],
        scalar,
    )


def _direct_shift(expr):
    """A fixed offset on a named column with a scalar literal fill."""
    if expr._op != "shift":
        return False
    source, offset, fill = expr._args
    return source._op == "col" and type(offset) is int and fill._op == "lit"


def evaluate(
    expr,
    columns,
    schema,
    height,
    *,
    schema_only=False,
    grouped=False,
    shift_history=None,
):
    """Return dtype, values, and whether the result broadcasts.

    Empty partitions need output types but never execute scalar arithmetic.
    """
    op, args = expr._op, expr._args
    if op == "alias":
        return evaluate(
            args[0],
            columns,
            schema,
            height,
            schema_only=schema_only,
            grouped=grouped,
            shift_history=shift_history,
        )
    if op == "replace_sequence":
        return (*_replacement_sequence(args[0]), False)
    if op == "materialized":
        return args[1], [] if schema_only else args[2], False
    if op == "col":
        dtype, _ = _compile(expr, schema)
        return dtype, columns[args[0]], False
    if not _special(expr):
        if _scalar(expr):
            dtype, read = _compile(expr, schema, grouped=True)
            if schema_only:
                return dtype, [], True
            if (
                op in ("count", "n_unique", "sum", "mean")
                and args[0]._op == "col"
            ):
                name = args[0]._args[0]
                values = columns[name]
                if op == "count":
                    return dtype, [height - values.count(None)], True
                if op == "n_unique":
                    return (
                        dtype,
                        [len(set(_column_keys(schema[name], values)))],
                        True,
                    )
                if schema[name] in (*_INTEGERS, "Boolean"):
                    # Zeros and nulls both contribute nothing to an integer total.
                    total = sum(filter(None, values))
                    if op == "sum":
                        return dtype, [_check_int(total, dtype)], True
                    count = height - values.count(None)
                    return dtype, [total / count if count else None], True
            return dtype, [read(columns, range(height))], True
        if not _contains_op(expr, _REDUCTIONS):
            return (*_evaluate_column(expr, columns, schema, height), False)
    if op == "over":
        source, partition, ordering, descending, nulls_last, mapping = args
        # Empty over() infers the projection schema without reducing a group.
        if height:
            _validate_group_quantiles(source)
        keys = []
        for key in partition._args:
            dtype, values, scalar = evaluate(
                key,
                columns,
                schema,
                height,
                schema_only=schema_only,
                grouped=grouped,
            )
            keys.append((dtype, _broadcast(values, scalar, height)))
        order = []
        for key in ordering._args:
            dtype, values, scalar = evaluate(
                key,
                columns,
                schema,
                height,
                schema_only=schema_only,
                grouped=grouped,
            )
            order.append((dtype, _broadcast(values, scalar, height)))
        if not keys and not order:
            raise ValueError(
                "over requires at least one partition or order key"
            )
        if (
            mapping == "explode"
            and height
            and _scalar(source)
            and not _contains_op(source, ("col", "over", *_REDUCTIONS))
        ):
            # A constant expression is independent of every partition.
            return evaluate(
                source,
                columns,
                schema,
                height,
                schema_only=schema_only,
                grouped=grouped,
            )

        if (
            height
            and not schema_only
            and not order
            and mapping == "group_to_rows"
            and _direct_shift(source)
            and source._args[1] >= 0
        ):
            column, lag, literal = source._args
            dtype, values, _ = evaluate(column, columns, schema, height)
            fill_type, fills, _ = evaluate(literal, columns, schema, height)
            if (
                len(literal._args) == 1
                and fill_type in _NUMBERS
                and dtype in _NUMBERS
            ):
                fill_type, fill = _literal_operand(fills[0], dtype)
                fills = [fill]
                signed = _signed_target(dtype, fill_type, literal=True)
                if signed:
                    dtype, values = signed, _signed_values(values, signed)
            history = {} if shift_history is None else shift_history
            return (
                *_grouped_lag(
                    keys, history, lag, dtype, values, fill_type, fills[0]
                ),
                False,
            )
        groups = _group_rows(keys, height)
        result = [] if mapping == "explode" else [None] * height
        read = None
        if _scalar(source) and not _special(source):
            dtype, read = _compile(source, schema, grouped=True)
        passes = _sort_passes(order, descending, nulls_last) if order else []
        inputs = _partition_inputs((source,), columns)
        # An empty partition still determines the output schema.
        for rows in groups if groups else [[]]:
            if passes:
                rows = _sort_rows(rows, passes)
            if read is not None:
                values, scalar = [read(columns, rows)] if rows else [], True
            else:
                subset = {
                    name: [values[i] for i in rows] for name, values in inputs
                }
                dtype, values, scalar = evaluate(
                    source,
                    subset,
                    schema,
                    len(rows),
                    schema_only=not rows,
                    grouped=grouped,
                )
            if mapping == "explode":
                if rows:
                    # Projection preserves an empty partition with one null.
                    # Grouped aggregation collects only surviving values.
                    result.extend(values if grouped else values or [None])
            else:
                if mapping == "join" and not scalar:
                    dtype = f"List({dtype})"
                    values, scalar = [tuple(values)], True
                for i, value in zip(
                    rows, _broadcast(values, scalar, len(rows))
                ):
                    result[i] = value
        return dtype, result, False

    # Metadata (such as interpolation modes) stays on the node. Only operands
    # participate in cardinality and broadcasting.
    children = [
        arg
        for arg in args
        if isinstance(arg, Expr) and arg._op != "quantile_list"
    ]
    if op == "extreme_by":
        children = [args[0], args[1], *args[2]._args]
    operands = [
        evaluate(
            child,
            columns,
            schema,
            height,
            schema_only=schema_only,
            grouped=grouped,
        )
        for child in children
    ]
    if op in ("shift", "fill_null", "fill_nan", "when", "coalesce"):
        # A scalar fill or branch can use the width of the data column.
        start = 1 if op == "when" else 0
        for i in range(start, len(children)):
            if children[i]._op != "lit" and operands[i][0] in _NUMBERS:
                target = operands[i][0]
                column = i
                break
        else:
            target = None

        if target is not None:
            for i in range(start, len(children)):
                child = children[i]
                if (
                    child._op == "lit"
                    and len(child._args) == 1
                    and operands[i][0] in _NUMBERS
                ):
                    value = child._args[0]
                    inferred, value = _literal_operand(value, target)
                    values = [] if schema_only else [value]
                    operands[i] = (inferred, values, True)

                    # A shift can introduce nulls on conversion. Branches
                    # and fills require the original values to fit.
                    signed = _signed_target(target, inferred, literal=True)
                    if signed and len(children) - start == 2:
                        _, source, scalar = operands[column]
                        converted = _signed_values(
                            source, signed, strict=op != "shift"
                        )
                        operands[column] = (signed, converted, scalar)

    if op in ("drop_nulls", "drop_nans"):
        dtype, values, _ = operands[0]
        if op == "drop_nulls":
            values = [value for value in values if value is not None]
        elif dtype in _FLOATS:
            values = [
                value for value in values if value is None or not isnan(value)
            ]
        return dtype, values, False
    if op in _EXTREME:
        dtype, values, _ = operands[0]
        size_type, sizes, scalar = operands[1]
        if size_type not in _INTEGERS or not scalar:
            raise TypeError("top_k and bottom_k require a scalar integer k")
        if schema_only:
            return dtype, [], False

        if op == "extreme_by":
            keys = [(key_type, key) for key_type, key, _ in operands[2:]]
            if any(len(key) != len(values) for _, key in keys):
                raise ValueError(
                    "sort keys must have the same length as the source"
                )
            top, reverse = args[3:]
        else:
            keys = [(dtype, values)]
            top, reverse = args[2], False

        rows = _extreme_indices(len(values), keys, sizes[0], top, reverse)
        return dtype, [values[i] for i in rows], False
    if op in _GATHER:
        dtype, values, _ = operands[0]
        if op == "gather_every":
            return dtype, values[args[1]], False
        indices = args[1]
        scalar = op == "get"
        if isinstance(indices, Expr):
            index_type, indices, one_index = operands[1]
            if index_type not in _INTEGERS:
                raise TypeError("gather requires integer indices")
            if scalar and not one_index:
                raise ValueError("get requires a scalar index expression")

        rows = _gather_positions(
            [] if schema_only else indices, len(values), args[2]
        )
        return dtype, _gather_values(values, rows), scalar
    if op == "interpolate":
        dtype, values, scalar = operands[0]
        return (*_interpolate_values(dtype, values, method=args[1]), scalar)
    if op == "interpolate_by":
        dtype, values, scalar = operands[0]
        coordinate_type, coordinates, _ = operands[1]
        return (
            *_interpolate_values(
                dtype,
                values,
                coordinates=coordinates,
                coordinate_dtype=coordinate_type,
            ),
            scalar,
        )
    if op in _DISTINCT_MASKS:
        return (
            *_column_distinct_mask(operands[0][0], operands[0][1], op),
            operands[0][2],
        )
    if op == "value_counts":
        dtype, values, _ = operands[0]
        return (
            *_value_counts(_output_name(args[0]), dtype, values, *args[1:]),
            False,
        )
    if op == "list_eval":
        body, inherited = args[1]
        return _list_eval(
            body,
            inherited,
            operands[0],
            columns,
            schema,
            height,
            schema_only=schema_only,
        )
    if op in _CHANGES:
        source, offset = operands
        dtype, values = _changes(
            expr, source[0], source[1], offset[1], schema_only=schema_only
        )
        scalar = source[2] and (op != "diff" or args[2] != "drop")
        return dtype, values, scalar
    if op == "replace":
        source, old, new, default = operands
        # The replacement table has its own length. Only the source and fallback align by row.
        scalar = source[2] and default[2]
        size = len(default[1]) if source[2] else len(source[1])
        values = _broadcast(source[1], source[2], size)
        fallbacks = _broadcast(default[1], default[2], size)
        return (
            *_replace_values(
                source[0],
                values,
                old,
                new,
                default[0],
                fallbacks,
                *args[4:],
                schema_only=schema_only,
            ),
            scalar,
        )
    if op == "is_in":
        return _membership(*operands, args[2])
    if op == "filter_values" and len(operands[1][1]) == 1:
        dtype, values, _ = operands[1]
        operands[1] = (dtype, values, True)
    sizes = [len(values) for _, values, scalar in operands if not scalar]
    scalar = not sizes
    size = sizes[0] if sizes else int(not schema_only)
    arrays = [
        _broadcast(values, singleton, size)
        for _, values, singleton in operands
    ]
    if op == "filter_values":
        _validate_filter_dtype(operands[1][0])
        return (
            operands[0][0],
            [v for v, keep in zip(*arrays) if keep is True],
            False,
        )
    if op in _EXTRA_REDUCTIONS:
        dtype, value = _extra_reduce(
            op,
            operands[0][0],
            arrays[0],
            arrays[1] if len(arrays) > 1 else None,
        )
        return dtype, [value], True
    if op in _ORDERED:
        return (*_ordered(expr, operands, arrays), scalar)
    if op in _ELEMENTWISE or op.startswith(("str_", "dt_", "list_")):
        return (*_elementwise(expr, operands, arrays), scalar)

    # Reuse the compiled arithmetic and reduction kernels on materialized children.
    data = {}
    types = {}
    normalized = []
    i = 0
    for arg in args:
        if not isinstance(arg, Expr) or arg._op == "quantile_list":
            normalized.append(arg)
            continue
        name = str(i)
        data[name], types[name] = arrays[i], operands[i][0]
        if op == "quantile" and i == 1:
            if not operands[i][2]:
                raise ValueError("quantile requires a scalar fraction")
            normalized.append(lit(None if schema_only else operands[i][1][0]))
        elif arg._op == "lit" and op not in _REDUCTIONS:
            normalized.append(arg)
        else:
            normalized.append(_column(name))
        i += 1
    node = Expr(op, *normalized)
    if op in _REDUCTIONS:
        dtype, read = _compile(node, types, grouped=True)
        return dtype, [] if schema_only else [read(data, range(size))], True
    return (*_evaluate_column(node, data, types, size), scalar)
