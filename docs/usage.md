# Using Piko

Piko works with small in-memory tables. Pass a dictionary of columns and use
expressions to compute values, filter rows, or summarize groups.

## Run a query in CPython

From the repository root, start a Python session with `uv run python`. You can
also install the checkout into an existing environment with `python -m pip install .`.

```python
import piko as pk

orders = pk.DataFrame(
    {
        'region': ['North', 'South', 'North', 'South'],
        'status': ['paid', 'paid', 'pending', 'paid'],
        'net_cents': [1_000, 750, 900, None],
        'tax_cents': [200, 150, 180, 0],
    }
)

summary = (
    orders.with_columns(
        (pk.col('net_cents') + pk.col('tax_cents')).alias('total_cents'),
    )
    .filter(pk.col('status').eq('paid') & ~pk.col('total_cents').is_null())
    .group_by('region')
    .agg(revenue_cents=pk.col('total_cents').sum())
    .sort('revenue_cents', descending=True)
)

assert summary.to_dicts() == [
    {'region': 'North', 'revenue_cents': 1_200},
    {'region': 'South', 'revenue_cents': 900},
]
```

`with_columns()` adds the computed total and keeps the existing columns.
`filter()` keeps paid orders with a known total. `agg()` names the summarized
column using the keyword argument. Use `summary.schema` to inspect the output
types, or `summary.head(1).to_dicts()` to export just the first row.

## Run a query in Monty

Install the optional Monty client in the host environment, for example by
starting a Python session with `uv run --with pydantic-monty python` from the
repository root. Mount `src` read-only at `/data` so the sandbox can import Piko.
Pass input columns through `inputs` and return row dictionaries to the host.

```python
from pathlib import Path

from pydantic_monty import Monty, MountDir

orders = {
    'region': ['North', 'South', 'North'],
    'total_cents': [1_200, None, 300],
}

query = """
import piko as pk

frame = pk.DataFrame(orders)
summary = frame.group_by("region").agg(
    revenue_cents=pk.col("total_cents").sum(),
)
summary.to_dicts()
"""

with (
    MountDir(
        host_path=Path.cwd() / 'src', virtual_path='/data', mode='read-only'
    ) as mount,
    Monty() as pool,
    pool.checkout() as session,
):
    rows = session.feed_run(query, inputs={'orders': orders}, mount=mount)

assert rows == [
    {'region': 'North', 'revenue_cents': 1_500},
    {'region': 'South', 'revenue_cents': 0},
]
```

In this example, the South group contains only null totals. `sum()` returns zero
for that group. Use `mean()` if you want a numeric average and a null result for
groups with no values.

See the [API reference](api.md) for all operations and the
[workflow examples](https://github.com/jaheba/piko/tree/main/examples) for more queries.
You can run and edit examples in the [interactive notebook](https://jaheba.github.io/piko/notebook/).
