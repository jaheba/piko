"""Deferred dataframe operations and bounded-memory CSV grouping."""

from piko._eval import _column_reduction, _compile
from piko._execution import _expressions, _projection_inputs, execute
from piko._expr import Expr, _column, _output_name
from piko._frame import DataFrame, _frame
from piko._io import _read_csv
from piko._schema import Int64, _check_int, _group_indices, _valid_dtype


def scan_csv(
    source,
    *,
    has_header=True,
    separator=",",
    schema=None,
    schema_overrides=None,
    null_values=None,
    n_rows=None,
) -> LazyFrame:
    """Defer opening a CSV path or parsing CSV bytes until collection."""
    if hasattr(source, "read"):
        raise TypeError("scan_csv requires a reusable path or bytes")
    return LazyFrame(
        source,
        {
            "has_header": has_header,
            "separator": separator,
            "schema": None if schema is None else dict(schema),
            "schema_overrides": dict(schema_overrides or {}),
            "null_values": null_values,
            "n_rows": n_rows,
        },
    )


class LazyFrame:
    """A reusable query built by DataFrame.lazy() or scan_csv()."""

    def __init__(self, source, options=None, steps=()):
        self._source = source
        self._options = options
        self._steps = steps

    def _append(self, op, args, kwargs):
        return LazyFrame(
            self._source, self._options, (*self._steps, (op, args, kwargs))
        )

    def filter(self, *predicates, **constraints) -> LazyFrame:
        return self._append("filter", predicates, constraints)

    def select(self, *columns, **named_columns) -> LazyFrame:
        return self._append("select", columns, named_columns)

    def with_columns(self, *columns, **named_columns) -> LazyFrame:
        return self._append("with_columns", columns, named_columns)

    def sort(self, by, *more_by, **options) -> LazyFrame:
        return self._append("sort", (by, *more_by), options)

    def head(self, n=5) -> LazyFrame:
        # Only adjacent steps can fuse. Leave invalid limits to eager validation.
        if (
            type(n) is int
            and n >= 0
            and self._steps
            and self._steps[-1][0] == "sort"
        ):
            _, keys, options = self._steps[-1]
            return LazyFrame(
                self._source,
                self._options,
                (*self._steps[:-1], ("_sort_prefix", (n, *keys), options)),
            )
        return self._append("head", (n,), {})

    def group_by(
        self, *columns, maintain_order=False, **named_keys
    ) -> LazyGroupBy:
        return LazyGroupBy(
            self._append(
                "group_by",
                columns,
                dict(maintain_order=maintain_order, **named_keys),
            )
        )

    def _optimized_steps(self):
        end = 0
        seen_projection = False
        for i, (op, _, _) in enumerate(self._steps):
            if op in ("select", "with_columns"):
                if op == "select" and seen_projection:
                    end = i + 1
                seen_projection = True
            elif op != "filter":
                break
        if not end:
            return self._steps
        if self._options is None:
            schema = self._source._schema
        else:
            schema = dict(self._options["schema"] or {})
            schema.update(self._options["schema_overrides"])
        return _prune_projections(self._steps, end, schema)

    def explain(self) -> str:
        """Describe the execution strategy without opening the source."""
        steps = self._optimized_steps()
        lines = ["DATAFRAME"]
        if self._options is not None:
            columns, end, limit = _plan(steps, self._options)
            lines = ["CSV SCAN " + (", ".join(columns) if columns else "*")]
            if limit is not None:
                kind = "MATCH LIMIT" if end else "ROW LIMIT"
                condition = (
                    " IF FULLY TYPED"
                    if not columns and not self._options["schema"]
                    else ""
                )
                lines.append(f"{kind} {limit}{condition}")
            elif end:
                lines.append("STREAM THROUGH AGG")
        for op, args, _ in steps:
            lines.append(
                f"TOP_K {args[0]}" if op == "_sort_prefix" else op.upper()
            )
        return "\n".join(lines)

    def collect(self) -> DataFrame:
        """Execute the plan with fresh state on every call."""
        steps = self._optimized_steps()
        frame = self._source
        if self._options is not None:
            columns, end, limit = _plan(steps, self._options)
            sink = None
            if end:
                sink = (
                    _Groups(steps[:end])
                    if limit is None
                    else _Matches(steps[: end - 1], limit)
                )
            frame = _read_csv(
                frame, columns=columns, sink=sink, limit=limit, **self._options
            )
            if frame is None:
                frame = sink.finish()
                steps = steps[end:]
        return execute(frame, steps)


class LazyGroupBy:
    """Grouping keys awaiting a deferred aggregation."""

    def __init__(self, query):
        self._query = query

    def agg(self, *columns, **named_columns) -> LazyFrame:
        return self._query._append("agg", columns, named_columns)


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


def _filter_inputs(args, kwargs, names):
    if not all(_inputs(expr, names) for expr in args):
        return False
    if any(
        isinstance(v, Expr) and not _inputs(v, names) for v in kwargs.values()
    ):
        return False
    names.update(kwargs)
    return True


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
            if not _filter_inputs(args, kwargs, needed):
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
            expr._op in ("sum", "mean", "count") and expr._args[0]._op == "col"
        ):
            column = expr._args[0]._args[0]
        else:
            return None
        result.append((_output_name(original), expr._op, column))
    return result


def _plan(steps, options):
    """Return source columns, steps executed in batches, and preview limit."""
    names = {}
    projection = None
    filtered = False
    types = dict(options["schema"] or {})
    types.update(options["schema_overrides"])
    for i, (op, args, kwargs) in enumerate(steps):
        if op == "filter":
            if not _filter_inputs(args, kwargs, names):
                break
            filtered = True
        elif op == "select":
            selected = {}
            if (
                not all(
                    _inputs(expr, selected)
                    for expr in _projection_inputs(args, kwargs)
                )
                or not selected
            ):
                break
            names.update(selected)
            # Later references are to the projected schema, possibly aliases.
            if projection is None:
                projection = list(names)
        elif op == "head":
            limit = args[0]
            if type(limit) is not int or limit < 0:
                break
            if not options["has_header"] and not options["schema"]:
                break
            # A bare scan with only overrides needs the header to verify coverage.
            if not types or any(
                name not in types or not _valid_dtype(types[name])
                for name in (projection or options["schema"] or ())
            ):
                break
            source_limit = options["n_rows"]
            if type(source_limit) is int and source_limit >= 0:
                limit = min(limit, source_limit)
            return projection, i + 1 if filtered else 0, limit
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
            if (options["has_header"] or options["schema"]) and all(
                name in types and _valid_dtype(types[name])
                for name in projection
            ):
                return projection, i + 2, None
            break
        else:
            break
    return projection, 0, None


class _Matches:
    """Collect a filtered prefix, never parsing past the last match."""

    def __init__(self, steps, limit):
        self.steps = steps
        self.remaining = limit
        self.height = 0
        self.data = None

    def consume(self, batch):
        frame = execute(batch, self.steps)
        if self.data is None:
            self.data = {name: [] for name in frame.columns}
            self.schema = frame.schema
        for name, values in frame._columns.items():
            self.data[name].extend(values)
        self.height += frame.height
        self.remaining -= frame.height

    def finish(self):
        return _frame(self.data, self.schema, self.height)


class _Groups:
    """Retain one reduction state per group across input batches."""

    def __init__(self, steps):
        self.prefix = steps[:-2]
        self.group = steps[-2:]
        self.keys = steps[-2][1]
        self.reductions = _reductions(*steps[-1][1:])
        self.indices = {}
        self.result = None
        self.readers = {}

    def consume(self, batch):
        frame = execute(batch, self.prefix)
        if self.result is None:
            # Compile once to validate names and types even on empty input.
            self.result = execute(frame.head(0), self.group)
            self.readers = {
                name: _column_reduction(
                    op, column, frame.schema.get(column), partial=True
                )
                for name, op, column in self.reductions
            }
        data = self.result._columns
        keys = [(frame.schema[k], frame._columns[k]) for k in self.keys]
        groups = _group_indices(keys, frame.height)
        for key, rows in groups.items():
            index = self.indices.get(key)
            if index is None:
                index = len(self.indices)
                self.indices[key] = index
                for k in self.keys:
                    data[k].append(frame._columns[k][rows[0]])
                for name, read in self.readers.items():
                    data[name].append(read(frame._columns, rows))
            else:
                for name, read in self.readers.items():
                    data[name][index] = read(
                        frame._columns, rows, data[name][index]
                    )

    def finish(self):
        data = self.result._columns
        for name, op, _ in self.reductions:
            if op == "mean":
                data[name] = [
                    total / count if count else None
                    for total, count in data[name]
                ]
            elif op == "sum" and self.result.schema[name] == Int64:
                for total in data[name]:
                    _check_int(total)
        return _frame(data, self.result.schema, len(self.indices))
