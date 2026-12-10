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
Aggregations skip nulls. The sum of an all-null group is zero and its mean is null.
`rows()` returns tuples in column order. Use `rows(named=True)` or `to_dicts()` for dictionaries and `head(n).to_dicts()` for a preview.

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

Run the eager Piko and Polars comparison on CPython using the locked development dependencies.

```sh
uv run --locked python benchmarks/compare_polars.py
uv run --locked python benchmarks/compare_polars.py --sizes 100 10000 --repeat 7
uv run --locked python benchmarks/compare_polars.py --memory
uv run --locked python benchmarks/compare_polars.py --memory --sizes 1000000 --workload sort to_dicts
```

The default timing sizes are 10, 100, 1,000, and 10,000 rows. The runner reports median
microseconds per call and the Piko-to-Polars time ratio. A ratio above 1 means
Piko took longer. It also reports the Python and Polars versions and Polars thread count.

Both libraries use the same seeded invoice data. The timing run checks output
schemas, values, and ordering. The filter, computed select, stable sort, grouped
sums, and `to_dicts()` cases use prebuilt frames and expressions. The construction
case converts Python columns into a frame. The invoice review case includes frame
construction, expression creation, filtering, sorting, and export to Python row
dictionaries. Input generation happens outside the timed calls.

Memory mode runs on macOS and Linux and defaults to 100,000 and 1,000,000 rows.
Each workload and backend runs in a fresh process. The two values in each cell
are peak resident memory after setup and peak resident memory through the end of
the call. These are process-wide peaks in MiB, including the interpreter, native
allocations, and Python input columns kept alive throughout the run. The two
values show whether the call raised the process peak. The runner checks that the
backends return the same number of rows.

## Proposed dataframe subset

Piko should cover small, eager, in-memory workflows that turn tool results into rows an agent can act on. The proposed API uses familiar Polars names. [Polars dataframe reference](https://docs.pola.rs/api/python/stable/reference/dataframe/index.html)

### First milestone — combine tool results

| Capability | Target behavior |
| --- | --- |
| Load and inspect records | `pk.from_dicts(records, schema=...)` accepts a list of row dictionaries. With inference, columns follow first appearance and missing fields become null. An explicit schema fixes column order and types. Missing fields become null, while unknown fields and type mismatches raise errors. `DataFrame(columns, schema=...)` also supports typed empty and all-null columns. `.columns`, `.height`, and `.width` expose frame metadata. |
| Inspect and reshape results | `slice(offset, length)` supports paging with non-negative offsets and lengths, stopping at the end of the frame. `rename(mapping)` and `drop(*columns)` preserve column order and reject unknown names. Renaming to a duplicate output name raises an error. |
| Stack batches | `pk.concat(frames)` appends rows from frames with the same ordered names and types. It preserves frame order and row order. |
| Match tables | `join(other, on=..., how=..., suffix="_right", validate="m:m")` supports `inner`, `left`, `semi`, and `anti` joins on one or more shared column names with matching types. A key with any null component never matches. Output follows left row order, then right match order within each left row. `semi` and `anti` filter the left frame. For `inner` and `left`, shared keys appear once, overlapping right-side non-key names receive the suffix, and unresolved name collisions raise an error. Cardinality checks support `1:1`, `1:m`, and `m:1` for matchable keys. |
| Keep one row per key | `unique(subset=None, keep="first")` compares all columns by default and supports `keep="last"`. Nulls compare equal for deduplication, and retained rows stay in input order. |
| Summarize and count | `pk.len()` counts rows, while `Expr.count()` counts non-null values. `Expr.min()` and `Expr.max()` accept numeric expressions, skip nulls, and return null when no values remain. Support these reductions and the existing `sum()` and `mean()` in both `group_by().agg()` and a reduction-only `select()`. A reduction-only `select()` returns one summary row even for an empty frame. |

This milestone should let the invoice reconciliation example match independently fetched invoices and payments and report invoices with no matching payment. It should also let the ticket triage example combine batches and keep the latest record per ticket after a stable sort.

### Second milestone — clean and classify rows

- Add `Expr.is_not_null()`, `Expr.is_in()` for a list or tuple of scalar values, and `Expr.fill_null()` for a compatible scalar or expression. Membership returns null for a null input and ignores null entries in the candidate list.
- Add strict `Expr.cast()` for `Int64` and `Float64` conversions and parsing numeric strings. Nulls pass through. Invalid strings, out-of-range values, and fractional values cast to `Int64` raise errors.
- Add `pk.when(predicate).then(value).otherwise(value)` for one conditional with expression or scalar branches. Require a Boolean or Null predicate and compatible branches. Treat a null predicate as false and evaluate only the selected branch for each row.
- Add `Expr.str.strip_chars()`, `to_lowercase()`, `starts_with()`, `ends_with()`, and `contains(..., literal=True)` for normalizing labels and matching literal text. String operations preserve nulls.
- Add numeric `abs()` and `round(decimals=0)` with ties rounded to even.
- Extend joins to `full` and to keys named separately with `left_on` and `right_on`. Full joins append right-only rows in right input order and fill missing values with null. Shared-name join keys take their value from whichever side is present.

Keep the scalar types `Boolean`, `Int64`, `Float64`, `String`, and `Null`, the explicit comparison methods, and the same public behavior on CPython and Monty. The shared test suite should cover output rows, schemas, ordering, and errors for each addition, including empty inputs, nulls, and duplicate keys. Python dictionaries and lists are the data boundary. Lazy execution, index alignment, nested and temporal types, user-defined callbacks, file I/O, and Arrow interoperability are outside this target.

## Run the tests

Piko supports Python 3.14 and newer. The test suite runs on CPython and includes Polars comparisons.

```sh
uv run pytest
```

GitHub Actions runs the same tests on pull requests and pushes to `main`.

Add a shared query for each new operation that targets Polars compatibility.

Run `prek install` once per checkout to format staged Python files and stubs
with Ruff before committing. If Ruff reformats a file, stage it again before
retrying the commit. You can also format manually with `uv run ruff format`.

To use Piko in your own Monty session, mount the directory containing the `piko` package at `/data`.
Pass the input columns as a dictionary of lists and use `pk.DataFrame(input_columns)` in the sandbox.
