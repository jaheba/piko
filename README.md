# Piko

Piko is a pure-Python dataframe library for small tables in CPython and Monty.
It has no runtime dependencies.

```python
import piko as pk

orders = pk.DataFrame(
    {
        "country": ["GB", "DE", "GB"],
        "status": ["paid", "refunded", "paid"],
        "amount": [12, 50, 15],
    }
)
result = (
    orders.filter(pk.col("status").eq("paid"))
    .group_by("country")
    .agg(revenue=pk.col("amount").sum())
    .sort("revenue", descending=True)
    .to_dicts()
)
assert result == [{"country": "GB", "revenue": 27}]
```

Frames accept a dictionary of equal-length lists or tuples. A column holds one type and can contain `None`.
Use `schema()` to inspect types, `select()` to choose or compute columns, and `with_columns()` to add or replace columns.
Transformations run when called. They return new frames and preserve the original frame.
Use `eq()`, `ne()`, `lt()`, `le()`, `gt()`, and `ge()` to build comparisons.
Comparisons with null return null. Use `is_null()` to test for null and combine Boolean expressions with `&`, `|`, and `~`.
Filters keep rows where the expression returns true.

Sorts are stable and put nulls last. Groups are returned in first-seen order.
Aggregations skip nulls. The sum of an all-null group is zero and its mean is null.
`rows()` returns tuples in column order. Use `rows(named=True)` or `to_dicts()` for dictionaries and `head(n).to_dicts()` for a preview.

Read the [usage guide](docs/usage.md) for CPython and Monty examples, or consult
the [API reference](docs/api.md) for method signatures and behavior.

## Agent workflows

Each example starts with sample columns returned by a tool and stores the result as a DataFrame.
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

Run any example from the repository root.

```sh
uv run python examples/invoice_reconciliation.py
```

To run an example with Polars, change `import piko as pk` to
`import polars as pk`. The test suite compares the resulting column names,
column order, and values.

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
