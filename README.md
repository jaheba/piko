# Piko

Piko is a pure-Python dataframe library for small tables in CPython and Monty.
It has no runtime dependencies.

```python
import piko as pk

orders = pk.DataFrame({
    "country": ["GB", "DE", "GB"],
    "status": ["paid", "refunded", "paid"],
    "amount": [12, 50, 15],
})
result = (
    orders.filter(pk.col("status").eq("paid"))
    .group_by("country")
    .agg(revenue=pk.col("amount").sum())
    .sort("revenue", descending=True)
    .rows()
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
`rows()` returns up to 100 row dictionaries. Use `head(n)` to preview larger frames.

## Agent workflows

Each example starts with sample columns returned by a tool and prints rows an agent can act on.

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
PYTHONPATH=src python examples/invoice_reconciliation.py
```

## Run the tests

Piko supports Python 3.10 and newer.

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
```

Install `pydantic-monty` in the test environment to run the same cases inside Monty.
The tests mount the package source read-only and use Monty's normal import path.

```sh
PIKO_TEST_MONTY=1 PYTHONPATH=src python -m unittest discover -s tests -v
```

To use Piko in your own Monty session, mount the directory containing the `piko` package at `/data`.
Pass the input columns as a dictionary of lists and use `pk.DataFrame(input_columns)` in the sandbox.
Set `PIKO_MONTY_BINARY` to run the tests against a local Monty worker.
