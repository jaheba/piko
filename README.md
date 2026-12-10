# Piko

Piko is a pure-Python dataframe library for small tables in CPython and Monty.
It has no runtime dependencies.

```python
import piko as pk

orders = pk.DataFrame(
    {
        'country': ['GB', 'DE', 'GB'],
        'status': ['paid', 'refunded', 'paid'],
        'amount': [12, 50, 15],
    }
)
result = (
    orders.filter(pk.col('status').eq('paid'))
    .group_by('country')
    .agg(revenue=pk.col('amount').sum())
    .sort('revenue', descending=True)
    .to_dicts()
)
assert result == [{'country': 'GB', 'revenue': 27}]
```

Frames accept a dictionary of equal-length lists or tuples. A column holds one type and can contain `None`.
Use `.schema` to inspect types, `.shape` for row and column counts, and `select()` or `with_columns()` to compute columns.
Transformations run when called. They return new frames and preserve the original frame.
Use comparison operators like `==` and `!=` on CPython. The `eq()`, `ne()`, `lt()`, `le()`, `gt()`, and `ge()` methods also work on Monty.
Comparisons with null return null. Use `is_null()` to test for null and combine Boolean expressions with `&`, `|`, and `~`.
Filters keep rows where the expression returns true.

Sorts are stable and put nulls first by default. Pass `nulls_last=True` to put them last. Groups are returned in first-seen order.
Pass expressions to `group_by().agg()` or use them in a reduction-only `select()`.
`pk.len()` counts all rows, while `Expr.count()` counts non-null values. The sum of an all-null group is zero and its mean is null.
`rows()` returns tuples in column order. Use `rows(named=True)` or `to_dicts()` for dictionaries and `head(n).to_dicts()` for a preview.
`join()` defaults to an inner join. Pass `how="left"` to keep every left row.

Read the [usage guide](docs/usage.md) for CPython and Monty examples, or consult
the [API reference](docs/api.md) for method signatures and behavior.

## Agent workflows

Each example processes sample data and stores the result as a DataFrame.
Printing a DataFrame shows its shape, column types, and values.

- [Invoice reconciliation](examples/invoice_reconciliation.py)
- [Ticket triage](examples/ticket_triage.py)
- [Tool costs](examples/tool_costs.py)
- [Model evaluations](examples/model_evals.py)
- [Latency regressions](examples/latency_regressions.py)
- [Stock reorders](examples/stock_reorders.py)
- [Missing evidence](examples/missing_evidence.py)
- [Failed runs](examples/failed_runs.py)
- [Currency normalization](examples/normalized_expenses.py)
- [Search ranking](examples/search_evidence.py)
- [Sales from CSV](examples/order_sales.py) reads [sample orders](examples/data/orders.csv), filters paid orders, and totals revenue and gross profit by region and category.

Run any example from the repository root.

```sh
uv run python examples/order_sales.py
```

To run an example with Polars, change `import piko as pk` to
`import polars as pk`. The test suite compares the resulting column names,
column order, and values.

## Performance benchmarks

Run all workloads with the locked development dependencies, or run a single
workload's file directly. By default, both libraries run on CPython. Add `--monty`
to compare Piko on Monty, Piko on CPython, and Polars on CPython. Use a Monty CLI
on `PATH` or supply a path to a local build. Repeat `--monty` to compare multiple
builds side by side.

```sh
uv run --locked python benchmarks/compare_polars.py
uv run --locked python benchmarks/project_columns.py --monty --sizes 100 10000
uv run --locked python benchmarks/group_totals.py --monty --sizes 100 10000
uv run --locked python benchmarks/compare_polars.py --memory
uv run --locked python benchmarks/invoice_review.py --memory --monty /path/to/monty
```

Timing defaults to 10, 100, 1,000, and 10,000 rows. The runner reports median
microseconds per call for each backend. With a single Monty build, the ratio
compares Piko on Monty with Polars on CPython.
It runs all requested sizes for each workload before moving to the next one.
Use `--workload` to select cases when invoking the shared runner.

All backends use the same seeded invoice data. Timing checks schemas and row
values on samples of up to 1,000 rows and checks output row counts at the requested
size. Imports and data generation finish before timing starts. Filtering, plain
projection, computed selection, stable sorting, grouped sums, and dictionary
export use prebuilt frames and expressions. Invoice review also times frame
construction and export to Python row dictionaries. Monty times calls inside the
interpreter without crossing the Python client boundary.

Memory mode runs on macOS and Linux and defaults to 100,000 and 1,000,000 rows.
The runner measures import, setup, and workload peaks in separate fresh processes.
Each cell shows setup and workload peak RSS in MiB above the import baseline.
This estimates the resident memory added by the data and operation, including
native allocations and source columns retained for the duration of the call.

## Proposed dataframe subset

Piko should cover small, eager, in-memory workflows that turn tool results into rows an agent can act on. The proposed API uses familiar Polars names. [Polars dataframe reference](https://docs.pola.rs/api/python/stable/reference/dataframe/index.html)

### First milestone — combine tool results

| Capability | Target behavior |
| --- | --- |
| Load and inspect records | [`pk.from_dicts()`](docs/api.md#dataframe) loads row dictionaries with optional explicit types. Extend `DataFrame(columns, schema=...)` to support typed empty and all-null columns, and expose `.height` and `.width`. |
| Inspect and reshape results | `slice(offset, length)` supports paging with non-negative offsets and lengths, stopping at the end of the frame. `rename(mapping)` and `drop(*columns)` preserve column order and reject unknown names. Renaming to a duplicate output name raises an error. |
| Stack batches | [`pk.concat(items, how="vertical")`](docs/api.md#dataframe) stacks frames in order. Use `"vertical_relaxed"` for numeric type promotion or `"diagonal"` to fill missing columns with nulls. |
| Match tables | Add a coalescing option for full joins that combines the two key columns. |
| Deduplicate rows | `unique(subset=None, keep="first")` compares all columns by default. It can keep the first or last occurrence, or keep only keys that appear once with `keep="none"`. Retained rows stay in input order. |
| Summarize | Use `Expr.min()` and `Expr.max()` for grouped and whole-frame reductions. Both skip nulls and return null when no values remain. |

The [invoice reconciliation example](examples/invoice_reconciliation.py) joins
independently fetched invoices and payments and reports invoices that need
review. The [ticket triage example](examples/ticket_triage.py) stacks batches
and keeps the latest record per ticket after a stable sort.

### Second milestone — clean and classify rows

- Add `Expr.is_not_null()`, `Expr.is_in()` for a list or tuple of scalar values, and `Expr.fill_null()` for a compatible scalar or expression. Membership returns null for a null input and ignores null entries in the candidate list.
- Add strict `Expr.cast()` for `Int64` and `Float64` conversions and parsing numeric strings. Nulls pass through. Invalid strings, out-of-range values, and fractional values cast to `Int64` raise errors.
- Add `pk.when(predicate).then(value).otherwise(value)` for one conditional with expression or scalar branches. Require a Boolean or Null predicate and compatible branches. Treat a null predicate as false and evaluate only the selected branch for each row.
- Add `Expr.str.strip_chars()`, `to_lowercase()`, `starts_with()`, `ends_with()`, and `contains(..., literal=True)` for normalizing labels and matching literal text. String operations preserve nulls.
- Add numeric `abs()` and `round(decimals=0)` with ties rounded to even.

Keep the scalar types `Boolean`, `Int64`, `Float64`, `String`, and `Null`, lists of scalars, the explicit comparison methods, and the same public behavior on CPython and Monty. The shared test suite should cover output rows, schemas, ordering, and errors for each addition, including empty inputs, nulls, and duplicate keys. Python dictionaries and lists are the data boundary. Lazy execution, index alignment, deeper nested and temporal types, user-defined callbacks, file I/O, and Arrow interoperability are outside this target.

## Run the tests

Piko supports Python 3.14 and newer. The test suite runs on CPython and includes Polars comparisons.

```sh
uv run pytest
```

GitHub Actions runs the same tests on pull requests and pushes to `main`.

Shared dataframe tests use the `pk` fixture to run with Piko and Polars.
The Monty suite imports the aggregation, record-loading, join, and batch
tests and runs them with Piko in Monty.

```sh
uv run --with pydantic-monty pytest tests/test_monty.py
```

Add a shared query for each new operation that targets Polars compatibility.

Run `prek install` once per checkout to format staged Python files and stubs
with Ruff before committing. If Ruff reformats a file, stage it again before
retrying the commit. You can also format manually with `uv run ruff format`.

To use Piko in your own Monty session, mount the directory containing the `piko` package at `/data`.
Pass the input columns as a dictionary of lists and use `pk.DataFrame(input_columns)` in the sandbox.
