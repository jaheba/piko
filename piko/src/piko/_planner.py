"""Plan row-wise rewrites, source projection and streaming boundaries."""

from piko._eval import _compile
from piko._execution import _expressions, _projection_inputs, execute
from piko._expr import Expr, _column, _contains_op, _output_name
from piko._schema import _valid_dtype
from piko._vector import _direct_shift, _referenced_columns


def _plan(steps, source, options, *, read_headers=False):
    """Plan without I/O first. Only collection can resolve CSV header dependencies."""
    schema = _source_schema(source, options)
    deferred = False
    for i, (op, _, _) in enumerate(steps):
        if op == "join":
            projected = _project_join(steps, i, source, options, read_headers)
            if projected is None:
                deferred = True
            else:
                steps = projected
            break
    return _input_plan(steps, schema, options), deferred


def _input_plan(steps, schema, options):
    """Return executable steps, input columns, streaming end, read limit and shift bounds."""
    steps = _optimize(steps, schema)
    if options is not None:
        return steps, *_scan(steps, options, schema)

    if len(steps) > 1 and steps[0][0] == "filter":
        # A pushed filter should not copy columns a later select discards.
        names, _, _, _ = _scan(steps, None, schema)
        if (
            names
            and len(names) < len(schema)
            and all(name in schema for name in names)
        ):
            return steps, names, 0, None, None
    return steps, None, 0, None, None


def _source_schema(source, options):
    if options is None:
        return source._schema
    types = dict(options["schema"] or {})
    types.update(options.get("schema_overrides", {}))
    return types


def _window_inputs(expressions):
    """Project explicit window inputs without treating the window as row-local."""
    if any(
        not isinstance(expr, Expr)
        or _contains_op(expr, ("selector", "list_eval"))
        for expr in expressions
    ) or not any(_contains_op(expr, ("over",)) for expr in expressions):
        return ()
    return _referenced_columns(expressions)


def _needs_header(options):
    return options is not None and options["schema"] is None


def _branch_schema(source, options, steps):
    """Resolve names without inferring data types for discarded columns."""
    from piko._frame import _frame
    from piko._io import _read_csv, read_parquet

    if _needs_header(options):
        # Only filters can precede this scan. They leave its names unchanged.
        if options.get("format") == "parquet":
            return read_parquet(source[0], n_rows=0)
        return _read_csv(source, schema_only=True, **{**options, "n_rows": 0})
    schema = _source_schema(source, options)
    empty = _frame({name: [] for name in schema}, schema, 0)
    return execute(empty, steps, schema_only=True)


def _join_inputs(steps):
    """Trace filters through the first explicit selection after a join."""
    needed = {}
    for op, args, kwargs in steps:
        if op == "filter" and _filter_inputs(args, kwargs, needed):
            continue
        if op != "select":
            return None
        expressions = _projection_inputs(args, kwargs)
        if not all(_inputs(expr, needed) for expr in expressions):
            inputs = _window_inputs(expressions)
            if not inputs:
                return None
            needed.update(dict.fromkeys(inputs))
        return needed
    return None


def _project_join(steps, i, source, scan_options, read_headers):
    """Push explicit output dependencies into both sides of a named-key join."""
    _, (right,), options = steps[i]
    needed = _join_inputs(steps[i + 1 :])
    membership = options["how"] in ("semi", "anti")
    if needed is None and not membership:
        return steps

    keys = []
    for side in ("left_on", "right_on"):
        by = options["on"] if options["on"] is not None else options[side]
        if by is None:
            return steps
        exprs = _expressions((by,))
        if any(expr._op != "col" for expr in exprs):
            return steps
        keys.append({expr._args[0] for expr in exprs})
    left_keys, right_keys = keys
    branches = (
        (source, scan_options, steps[:i]),
        (right._source, right._options, right._steps),
    )
    dynamic = False
    for _, scan, prefix in branches:
        if _needs_header(scan):
            if not scan.get("has_header", True) or any(
                op != "filter" for op, _, _ in prefix
            ):
                return steps
            dynamic = True
        elif any(op == "join" for op, _, _ in prefix):
            return steps
    if dynamic and not read_headers:
        return None

    left, other = (_branch_schema(*branch) for branch in branches)
    how = options["how"]
    merge = options["coalesce"]
    if merge is None:
        merge = how != "full"
    if dynamic:
        # Headers establish names and collisions, not key types. The real
        # join checks key types and uniqueness after reading selected fields.
        if not left_keys.issubset(left.columns) or not right_keys.issubset(
            other.columns
        ):
            return steps
        joined = (
            left
            if membership
            else left._joined(
                other,
                [],
                [],
                left_keys if merge and how == "right" else (),
                right_keys if merge and how != "right" else (),
                options["suffix"],
            )
        )
    else:
        joined = left.join(other, **options)
    if needed is None:
        # Membership joins never expose the right payload.
        needed = left._schema
    if any(name not in joined._schema for name in needed):
        return steps
    visible = set(left.columns)
    if how == "right" and merge:
        visible -= left_keys
    keep = left_keys | (visible & set(needed))
    if not membership and (not merge or how == "right"):
        # A visible right key must keep its original name for the join.
        keep.update(visible & right_keys)

    right_inputs = []
    for name in other.columns:
        if name in right_keys:
            right_inputs.append(name)
        elif not membership:
            output = name + options["suffix"] if name in visible else name
            if output not in needed:
                continue
            if output != name and name not in keep:
                # Restore the suffix when the conflicting left column is gone.
                if output in right_keys:
                    return steps
                right_inputs.append(_column(name).alias(output))
            else:
                right_inputs.append(name)
    if len(right_inputs) < other.width or any(
        isinstance(x, Expr) for x in right_inputs
    ):
        right = right.select(*right_inputs)
    prefix = steps[:i]
    if len(keep) < left.width:
        columns = tuple(name for name in left.columns if name in keep)
        prefix = (*prefix, ("select", columns, {}))
    return (*prefix, ("join", (right,), options), *steps[i + 1 :])


def _optimize(steps, schema):
    if len(steps) < 2:
        return steps
    # Move predicates first so that columns used only by the filter
    # are no longer carried through later projections.
    steps = _rewrite(steps)
    end = 0
    seen_projection = False
    for i, (op, _, _) in enumerate(steps):
        if op in ("select", "with_columns"):
            if op == "select" and seen_projection:
                end = i + 1
            seen_projection = True
        elif op != "filter":
            break
    return _prune_projections(steps, end, schema) if end else steps


def _inputs(expr, names):
    """Only allow operations whose result depends on the current row."""
    if not isinstance(expr, Expr):
        return False
    if expr._op == "col":
        names[expr._args[0]] = None
        return True
    if expr._op == "lit":
        return True
    if expr._op == "alias":
        return _inputs(expr._args[0], names)
    if expr._op not in (
        "add",
        "sub",
        "mul",
        "div",
        "mod",
        "floordiv",
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
        "and",
        "or",
        "not",
        "is_null",
        "is_not_null",
    ):
        return False
    return all(_inputs(arg, names) for arg in expr._args)


def _rewrite(steps):
    """Keep the original plan intact for reuse and unoptimized explain()."""
    result = []
    for step in steps:
        op, args, _ = step
        if op == "head" and result and result[-1][0] == "sort":
            n = args[0]
            if type(n) is int and n >= 0:
                _, keys, options = result[-1]
                result[-1] = ("_sort_prefix", (n, *keys), options)
                continue
        if op == "filter":
            # Never cross another filter, a limit, ordering or a group boundary.
            pos = len(result)
            while pos and result[pos - 1][0] in ("select", "with_columns"):
                pushed = _through_projection(step, result[pos - 1])
                if pushed is None:
                    break
                step = pushed
                pos -= 1
            result.insert(pos, step)
        else:
            result.append(step)
    return tuple(result)


def _predicates(args, kwargs):
    predicates = [
        _column(arg) if isinstance(arg, str) else arg for arg in args
    ]
    predicates.extend(
        _column(name).eq(value) for name, value in kwargs.items()
    )
    return predicates


def _group_predicate(prefix):
    """Keep row indices when only direct column selections follow a filter."""
    if not prefix or prefix[0][0] != "filter":
        return None
    tests = _predicates(*prefix[0][1:])
    if len(tests) != 1:
        return None
    for op, args, kwargs in prefix[1:]:
        if op != "select" or not all(
            expr._op == "col" for expr in _projection_inputs(args, kwargs)
        ):
            return None
    return tests[0]


def _through_projection(step, projection):
    """Move a row predicate only through columns it can read unchanged."""
    _, args, kwargs = step
    predicates = _predicates(args, kwargs)
    required = {}
    if not all(_inputs(expr, required) for expr in predicates) or not required:
        return None

    op, columns, named = projection
    outputs = {}
    sources = {}
    for expr in _projection_inputs(columns, named):
        if not _inputs(expr, sources):
            return None
        name = _output_name(expr)
        if name in outputs:
            return None
        while expr._op == "alias":
            expr = expr._args[0]
        outputs[name] = expr
    if op == "select" and not sources:
        # A scalar-only selection produces a single row.
        return None

    aliases = {}
    for name in required:
        if name not in outputs:
            if op == "select":
                return None
            continue
        expr = outputs[name]
        if expr._op != "col":
            return None
        if expr._args[0] != name:
            aliases[name] = expr
    if not aliases:
        return step
    return (
        "filter",
        tuple(_rename_columns(expr, aliases) for expr in predicates),
        {},
    )


def _rename_columns(expr, aliases):
    if expr._op == "col":
        return aliases.get(expr._args[0], expr)
    if expr._op == "lit":
        return expr
    return Expr(
        expr._op,
        *(
            _rename_columns(arg, aliases) if isinstance(arg, Expr) else arg
            for arg in expr._args
        ),
    )


def _filter_inputs(args, kwargs, names):
    if not kwargs and len(args) == 1 and isinstance(args[0], Expr):
        return _inputs(args[0], names)
    return all(_inputs(expr, names) for expr in _predicates(args, kwargs))


def _prune_projections(steps, end, schema):
    """Trace a row-wise selection back through aliases and sibling expressions."""
    # Resolve each expression against its input, even when its output will
    # be pruned. A missing column or duplicate alias must still fail.
    projections = {}
    for i, (op, args, kwargs) in enumerate(steps[:end]):
        if op == "filter":
            continue
        outputs = {}
        types = {}
        for expr in _projection_inputs(args, kwargs):
            deps = {}
            if not _inputs(expr, deps) or any(
                name not in schema or not _valid_dtype(schema[name])
                for name in deps
            ):
                return steps
            name = _output_name(expr)
            if name in outputs:
                raise ValueError(f"duplicate output column {name!r}")
            outputs[name] = (expr, deps)
            types[name] = _compile(expr, schema)[0]
        if not outputs:
            return steps
        projections[i] = outputs
        schema = {**schema, **types} if op == "with_columns" else types

    needed = dict.fromkeys(schema)
    result = list(steps)
    for i in reversed(range(end)):
        op, args, kwargs = steps[i]
        if op == "filter":
            if i and not _filter_inputs(args, kwargs, needed):
                return steps
            continue
        outputs = projections[i]
        keep = []
        inputs = {}
        for name in needed:
            if name in outputs:
                expr, deps = outputs[name]
                keep.append(expr)
                inputs.update(deps)
            elif op == "with_columns":
                keep.append(_column(name))
                inputs[name] = None
            else:
                return steps
        # A scalar-only select would collapse the original row count.
        if not inputs:
            return steps
        result[i] = ("select", tuple(keep), {})
        needed = inputs
    # The preceding projection already emits the columns in requested order.
    if result[end - 2][0] == "select" and all(
        expr._op == "col" for expr in result[end - 1][1]
    ):
        result.pop(end - 1)
    return tuple(result)


def _reductions(args, kwargs):
    result = []
    for expr in _expressions(args, kwargs):
        original = expr
        while expr._op == "alias":
            expr = expr._args[0]
        if expr._op == "len":
            column = None
        elif (
            expr._op in ("sum", "mean", "count", "min", "max", "first", "last")
            and expr._args[0]._op == "col"
        ):
            column = expr._args[0]._args[0]
        else:
            return None
        result.append((_output_name(original), expr, column))
    return result


def _shift_bounds(expressions, names):
    """Recognize shifts that can stream together in input order."""
    back = ahead = 0
    grouped = None
    for expr in expressions:
        if _inputs(expr, names):
            continue
        if not isinstance(expr, Expr):
            return None
        while expr._op == "alias":
            expr = expr._args[0]
        window = expr._op == "over"
        if window:
            expr, by, order, _, _, mapping = expr._args
            if order._args or mapping != "group_to_rows" or not by._args:
                return None
            if any(key._op != "col" for key in by._args):
                return None
            for key in by._args:
                names[key._args[0]] = None
        if not _direct_shift(expr) or (
            grouped is not None and grouped != window
        ):
            return None
        source, offset, _ = expr._args
        # A future row in one partition can be arbitrarily far away.
        if window and offset < 0:
            return None
        names[source._args[0]] = None
        grouped = window
        back = max(back, offset)
        ahead = max(ahead, -offset)
    return (back, ahead, grouped) if grouped is not None else None


def _scan(steps, options, types):
    """Return source columns, steps executed in batches, and preview limit."""
    names = {}
    projection = None
    filtered = False
    shift = None
    for i, (op, args, kwargs) in enumerate(steps):
        if op == "filter":
            if not _filter_inputs(args, kwargs, names):
                break
            filtered = True
        elif op in ("select", "with_columns"):
            selected = {}
            expressions = _projection_inputs(args, kwargs)
            bounds = None
            if not all(_inputs(expr, selected) for expr in expressions):
                selected = {}
                bounds = _shift_bounds(expressions, selected)
                if bounds is None:
                    if projection is None and op == "select":
                        inputs = _window_inputs(expressions)
                        if inputs:
                            names.update(dict.fromkeys(inputs))
                            projection = list(names)
                    break
            if op == "with_columns":
                if options is None:
                    break
                if projection is None:
                    if not options["schema"]:
                        break
                    projection = list(options["schema"])
            elif not selected:
                break
            elif projection is None:
                # Later references belong to the projected schema, possibly aliases.
                selected.update(names)
                projection = list(selected)
                if options is None:
                    break
            if bounds is not None:
                if (
                    shift is not None
                    or not (
                        options.get("has_header", True) or options["schema"]
                    )
                    or not all(
                        name in types and _valid_dtype(types[name])
                        for name in projection
                    )
                ):
                    break
                shift = (i, bounds)
        elif options is None:
            break
        elif op in ("head", "_sort_prefix", "top_k", "bottom_k"):
            limit = args[0]
            if type(limit) is not int or limit < 0:
                break
            if not options.get("has_header", True) and not options["schema"]:
                break
            # A bare scan with only overrides needs the header to verify coverage.
            if not types or any(
                name not in types or not _valid_dtype(types[name])
                for name in (projection or options["schema"] or ())
            ):
                break
            if op != "head":
                # Ranking requires every record. Only the sort keys can be
                # recomputed on a smaller set, so they must be row-local.
                keys = args[1:] if op == "_sort_prefix" else (kwargs["by"],)
                if not all(_inputs(expr, {}) for expr in _expressions(keys)):
                    break
                return projection, i + 1, None, shift
            if shift is not None and filtered:
                # A match can depend on future rows. Keep the head after the shift.
                break
            if limit and shift is not None:
                _, (_, ahead, _) = shift
                limit += ahead
            source_limit = options["n_rows"]
            if type(source_limit) is int and source_limit >= 0:
                limit = min(limit, source_limit)
            return projection, i + 1 if filtered else 0, limit, None
        elif (
            op == "group_by"
            and args
            and all(isinstance(k, str) for k in args)
            and len(kwargs) == 1
        ):
            _, columns, named = steps[i + 1]
            reductions = _reductions(columns, named)
            if reductions is None:
                break
            names.update(dict.fromkeys(args))
            for _, _, column in reductions:
                if column is not None:
                    names[column] = None
            projection = projection or list(names)
            # Without a header or schema the first nonblank record sets the width.
            if (options.get("has_header", True) or options["schema"]) and all(
                name in types and _valid_dtype(types[name])
                for name in projection
            ):
                return projection, i + 2, None, shift
            break
        else:
            break
    end = shift[0] + 1 if shift is not None else 0
    return projection, end, None, shift
