"""Deferred dataframe operations and batched CSV and Parquet execution."""

from piko._concat import concat
from piko._eval import _batch_reduction
from piko._execution import (
    _ExpressionArg,
    _predicate_indices,
    _project,
    execute,
)
from piko._frame import DataFrame, _frame
from piko._io import _parquet, _read_csv
from piko._join import JoinHow, JoinOrder, JoinValidation
from piko._planner import (
    _filter_inputs,
    _group_predicate,
    _input_plan,
    _plan,
    _predicates,
    _reductions,
)
from piko._schema import _group_indices, _number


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
    """Defer reading one or more CSV paths or byte strings until collection."""
    if isinstance(source, list):
        if not source:
            raise ValueError("scan_csv requires at least one source")
        if any(part is None or hasattr(part, "read") for part in source):
            raise TypeError("scan_csv requires reusable paths or bytes")
        source = source.copy()
    elif hasattr(source, "read"):
        raise TypeError("scan_csv requires a reusable path or bytes")
    if isinstance(null_values, (list, dict)):
        null_values = null_values.copy()
    return _query(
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


def scan_parquet(
    source,
    *,
    n_rows=None,
    int96_as_ns=False,
    zstd_dict=None,
    external_files=None,
) -> LazyFrame:
    """Defer reading Parquet data until the query is collected.

    Supply a path, bytes, a seekable binary stream, or a list of these sources.
    Keep streams open for collection. The n_rows limit applies across all
    sources before filtering.
    """
    sources = source.copy() if isinstance(source, list) else [source]
    if not sources:
        raise ValueError("scan_parquet requires at least one source")
    for part in sources:
        # A scan can be collected repeatedly. The reader seeks to the end
        # on each collection, so it never depends on the initial position.
        if part is None or (
            hasattr(part, "read")
            and not (hasattr(part, "seekable") and part.seekable())
        ):
            raise TypeError(
                "scan_parquet requires paths, bytes or seekable streams"
            )
    if n_rows is not None and (type(n_rows) is not int or n_rows < 0):
        raise ValueError("n_rows must be a nonnegative integer")
    return _query(
        sources,
        {
            "format": "parquet",
            "read_options": {
                "int96_as_ns": int96_as_ns,
                "zstd_dict": zstd_dict,
                "external_files": external_files,
            },
            "schema": None,
            "n_rows": n_rows,
        },
    )


def _query(source, options, steps=()):
    """Build a derived plan without constructing or reading a new source."""
    query = object.__new__(LazyFrame)
    query._init_plan(source, options, steps)
    return query


class LazyFrame:
    """A reusable query over in-memory data or a deferred file scan."""

    def __init__(
        self, data=None, schema=None, *, schema_overrides=None, orient=None
    ):
        """Accept the same in-memory data and constructor options as DataFrame."""
        if isinstance(data, DataFrame):
            if (
                schema is not None
                or schema_overrides is not None
                or orient is not None
            ):
                raise TypeError("schema and orient options require raw data")
            frame = data
        else:
            frame = DataFrame(
                data, schema, schema_overrides=schema_overrides, orient=orient
            )
        self._init_plan(frame, None, ())

    def _init_plan(self, source, options, steps):
        self._source = source
        self._options = options
        self._steps = steps
        self._prepared = None

    def _append(self, op, args, kwargs):
        # A caller may reuse a list when constructing a second query.
        if len(args) == 1 and isinstance(args[0], list):
            args = (tuple(args[0]),)
        if op in ("sort", "join", "top_k", "bottom_k"):
            kwargs = {
                key: tuple(value) if isinstance(value, list) else value
                for key, value in kwargs.items()
            }
        return _query(
            self._source, self._options, (*self._steps, (op, args, kwargs))
        )

    def filter(self, *predicates, **constraints) -> LazyFrame:
        """Keep rows matching all predicates and equality constraints."""
        return self._append("filter", predicates, constraints)

    def select(self, *columns, **named_columns) -> LazyFrame:
        """Select columns and expressions in the requested order."""
        return self._append("select", columns, named_columns)

    def with_columns(self, *columns, **named_columns) -> LazyFrame:
        """Plan column changes, evaluating each against the same input."""
        return self._append("with_columns", columns, named_columns)

    def sort(self, by, *more_by, **options) -> LazyFrame:
        """Order rows by one or more keys when the query runs."""
        return self._append("sort", (by, *more_by), options)

    def head(self, n=5) -> LazyFrame:
        """Limit the query to its first n rows at this point in the plan."""
        return self._append("head", (n,), {})

    limit = head

    def top_k(
        self,
        k: int,
        *,
        by: _ExpressionArg,
        reverse: bool | list[bool] | tuple[bool, ...] = False,
    ) -> LazyFrame:
        """Keep the largest k rows, preferring non-null keys."""
        return self._append("top_k", (k,), {"by": by, "reverse": reverse})

    def bottom_k(
        self,
        k: int,
        *,
        by: _ExpressionArg,
        reverse: bool | list[bool] | tuple[bool, ...] = False,
    ) -> LazyFrame:
        """Keep the smallest k rows, preferring non-null keys."""
        return self._append("bottom_k", (k,), {"by": by, "reverse": reverse})

    def join(
        self,
        other: LazyFrame,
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
    ) -> LazyFrame:
        """Defer a join, allowing each input plan to optimize independently."""
        if not isinstance(other, LazyFrame):
            raise TypeError("join expects a LazyFrame on the right")
        return self._append(
            "join",
            (other,),
            {
                "on": on,
                "how": how,
                "left_on": left_on,
                "right_on": right_on,
                "suffix": suffix,
                "validate": validate,
                "nulls_equal": nulls_equal,
                "coalesce": coalesce,
                "maintain_order": maintain_order,
            },
        )

    def group_by(
        self, *columns, maintain_order=False, **named_keys
    ) -> LazyGroupBy:
        """Define grouping keys for a subsequent lazy aggregation."""
        if len(columns) == 1 and isinstance(columns[0], (list, tuple)):
            columns = tuple(columns[0])
        return LazyGroupBy(
            self._append(
                "group_by",
                columns,
                dict(maintain_order=maintain_order, **named_keys),
            )
        )

    def _prepare(self):
        # Reuse the plan, never the source data or per-collection accumulators.
        if self._prepared is None:
            self._prepared = _plan(self._steps, self._source, self._options)
        return self._prepared

    def explain(self, *, optimized=True) -> str:
        """Show the optimized or original operations without opening the source."""
        plan, deferred = (
            self._prepare()
            if optimized
            else ((self._steps, None, 0, None, None), False)
        )
        steps, columns, end, limit, _ = plan
        if self._options is None:
            lines = [
                "DATAFRAME" + (" " + ", ".join(columns) if columns else "")
            ]
        else:
            kind = self._options.get("format", "csv").upper()
            lines = [
                kind + " SCAN " + (", ".join(columns) if columns else "*")
            ]
            condition = (
                " IF FULLY TYPED"
                if not columns and not self._options["schema"]
                else ""
            )
            if limit is not None:
                kind = "MATCH LIMIT" if end else "ROW LIMIT"
                lines.append(f"{kind} {limit}{condition}")
            elif end:
                target = steps[end - 1][0]
                target = (
                    "TOP_K" if target == "_sort_prefix" else target.upper()
                )
                lines.append(f"STREAM THROUGH {target}{condition}")
        for op, args, kwargs in steps:
            if op == "join":
                if deferred:
                    parquet = any(
                        (branch._options or {}).get("format") == "parquet"
                        for branch in (self, args[0])
                    )
                    lines.append(
                        "PROJECT AT COLLECTION USING FILE SCHEMAS"
                        if parquet
                        else "PROJECT AT COLLECTION USING CSV HEADERS"
                    )
                    deferred = False
                lines.append(f"{kwargs['how'].upper()} JOIN")
                right = args[0].explain(optimized=optimized)
                lines.extend("  " + line for line in right.splitlines())
                lines.append("END JOIN")
                continue
            name = "TOP_K" if op == "_sort_prefix" else op.upper()
            if name in ("TOP_K", "BOTTOM_K"):
                name += f" {args[0]}"
            lines.append(name)
        return "\n".join(lines)

    def collect(self) -> DataFrame:
        """Execute the plan with fresh state on every call."""
        return self._collect(False)

    def collect_schema(self) -> dict[str, str]:
        """Resolve the ordered output schema without collecting result rows."""
        return self._collect(True).schema

    def _collect(self, schema_only):
        plan, deferred = self._prepare()
        if deferred:
            # Paths can change between collections. Never cache their headers.
            plan, _ = _plan(
                self._steps, self._source, self._options, read_headers=True
            )
        steps, columns, end, limit, shift = plan
        frame = self._source
        if self._options is None:
            if columns:
                frame = frame._take_columns(columns)
            if schema_only:
                frame = frame.head(0)
            elif not steps:
                return frame._clone()
        elif self._options.get("format") == "parquet":
            return self._collect_parquet(steps, columns, schema_only)
        elif schema_only:
            frame = _read_csv(
                frame, columns=columns, schema_only=True, **self._options
            )
        else:
            sink = _stream_sink(steps[:end], limit, shift) if end else None
            frame = _read_csv(
                frame, columns=columns, sink=sink, limit=limit, **self._options
            )
            if frame is None:
                frame = sink.finish()
                steps = steps[end:]
        return execute(frame, steps, schema_only=schema_only)

    def _collect_parquet(self, steps, columns, schema_only):
        parquet = _parquet()
        options = self._options["read_options"]
        if schema_only:
            empty = parquet.read_parquet(
                self._source[0], columns=columns, n_rows=0, **options
            )
            return execute(empty, steps, schema_only=True)

        # Plan inside the first file's lifetime, so collection sees the
        # exact footer used for planning even on non-seekable mounts.
        def plan(schema):
            return self._parquet_plan(steps, schema)

        frame, tail = parquet._scan_into(self._source, columns, options, plan)
        return execute(frame, tail, schema_only=False)

    def _parquet_plan(self, steps, schema):
        options = {**self._options, "schema": schema}
        steps, projected, end, limit, shift = _input_plan(
            steps, schema, options
        )
        n_rows = options["n_rows"]
        if limit is not None and (not end or limit == 0):
            n_rows = limit
        predicates = ()
        # A filter containing a reduction or shift can depend on rows in
        # groups that a different condition would otherwise exclude.
        if (
            steps
            and steps[0][0] == "filter"
            and _filter_inputs(*steps[0][1:], {})
        ):
            predicates = _predicates(*steps[0][1:])
        sink = _stream_sink(steps[:end], limit if end else None, shift)
        return projected, n_rows, sink, predicates, steps[end:]


class LazyGroupBy:
    """Grouping keys awaiting a deferred aggregation."""

    def __init__(self, query):
        """Store the grouped query for a deferred aggregation."""
        self._query = query

    def agg(self, *columns, **named_columns) -> LazyFrame:
        """Plan one result row per group using the supplied expressions."""
        return self._query._append("agg", columns, named_columns)


def _stream_sink(steps, limit, shift):
    if limit is not None:
        return _Matches(steps[:-1], limit)
    if shift is not None:
        i, bounds = shift
        downstream = _stream_sink(steps[i + 1 :], None, None)
        back, ahead, grouped = bounds
        if grouped:
            return _GroupedShifts(steps[:i], steps[i], downstream)
        return _Shifts(steps[:i], steps[i : i + 1], (back, ahead), downstream)
    if not steps:
        return _Matches((), None)
    if steps[-1][0] == "agg":
        return _Groups(steps)
    return _TopK(steps)


class _Shifts:
    """Evaluate the same projection as eager on overlapping input batches."""

    def __init__(self, prefix, projection, bounds, sink):
        self.prefix = prefix
        self.projection = projection
        self.back, self.ahead = bounds
        self.sink = sink
        self.batch_size = max(
            getattr(sink, "batch_size", 2048), self.back + self.ahead
        )
        self.buffer = None
        self.skip = 0

    def consume(self, batch):
        frame = execute(batch, self.prefix)
        if self.buffer is not None and self.buffer.height:
            frame = concat([self.buffer, frame])
        # Future rows are pending. Earlier rows supply context but have
        # already been emitted, so skip them when forwarding the result.
        stop = max(0, frame.height - self.ahead)
        if stop > self.skip:
            projected = execute(frame, self.projection)
            self.sink.consume(projected.slice(self.skip, stop - self.skip))
        start = max(0, stop - self.back)
        self.buffer = frame.slice(start)
        self.skip = stop - start

    def finish(self):
        if not self.buffer.height or self.skip < self.buffer.height:
            projected = execute(self.buffer, self.projection)
            self.sink.consume(projected.slice(self.skip))
        return self.sink.finish()


class _GroupedShifts:
    """Keep window history local to one collection, keyed by output column."""

    def __init__(self, prefix, projection, sink):
        self.prefix = prefix
        self.projection = projection
        self.sink = sink
        self.history = {}
        self.batch_size = getattr(sink, "batch_size", 2048)

    def consume(self, batch):
        frame = execute(batch, self.prefix)
        op, args, named = self.projection
        self.sink.consume(
            _project(
                frame,
                args,
                named,
                extend=op == "with_columns",
                shift_history=self.history,
            )
        )

    def finish(self):
        return self.sink.finish()


class _TopK:
    """Rank the previous winners before the next batch to preserve ties."""

    def __init__(self, steps):
        self.prefix = steps[:-1]
        self.rank = steps[-1:]
        self.winners = None
        # Avoid repeatedly sorting a large survivor set for a tiny new batch.
        self.batch_size = max(2048, 2 * steps[-1][1][0])

    def consume(self, batch):
        frame = execute(batch, self.prefix)
        if self.winners is not None:
            frame = concat([self.winners, frame])
        self.winners = execute(frame, self.rank)

    def finish(self):
        return self.winners


class _Matches:
    """Collect output batches, optionally stopping at the last requested match."""

    def __init__(self, steps, limit):
        self.steps = steps
        self.remaining = limit
        self.height = 0
        self.data = None

    def consume(self, batch):
        frame = execute(batch, self.steps)
        if self.remaining is not None and frame.height > self.remaining:
            frame = frame.head(self.remaining)
        if self.data is None:
            self.data = {name: [] for name in frame.columns}
            self.schema = frame.schema
        for name, values in frame._columns.items():
            self.data[name].extend(values)
        self.height += frame.height
        if self.remaining is not None:
            self.remaining -= frame.height

    def finish(self):
        return _frame(self.data, self.schema, self.height)


class _Groups:
    """Retain one reduction state per group across input batches."""

    def __init__(self, steps):
        self.prefix = steps[:-2]
        self.predicate = _group_predicate(self.prefix)
        if self.predicate is not None:
            self.prefix = self.prefix[1:]
        self.group = steps[-2:]
        self.keys = steps[-2][1]
        self.reductions = _reductions(*steps[-1][1:])
        self.indices = {}
        self.result = None
        self.readers = {}

    def consume(self, batch):
        selected = None
        if self.predicate is not None:
            selected = _predicate_indices(batch, self.predicate)
            if len(selected) == batch.height:
                selected = None
        frame = execute(batch, self.prefix)
        if self.result is None:
            # Compile once to validate names and types even on empty input.
            self.result = execute(frame.head(0), self.group)
            self.readers = {
                name: _batch_reduction(expr, column, frame._schema)
                for name, expr, column in self.reductions
            }
        data = self.result._columns
        keys = [(frame._schema[k], frame._columns[k]) for k in self.keys]
        groups = _group_indices(keys, frame.height, selected)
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
        for name, expr, _ in self.reductions:
            dtype = self.result.schema[name]
            if expr._op == "mean":
                data[name] = [
                    _number(total / count, dtype) if count else None
                    for total, count in data[name]
                ]
            elif expr._op == "sum":
                data[name] = [_number(total, dtype) for total in data[name]]
        return _frame(data, self.result.schema, len(self.indices))
