---
hide:
  - navigation
---

# Getting started

## Install Piko

Use Python 3.14 or newer. The distribution is called `piko-piko` and the
Python import is `piko`. There are no runtime dependencies.

```sh
python -m pip install piko-piko
```

For [numeric arrays](api.md#numeric-arrays) on CPython, install `piko-np`.
For [scientific computing](api.md#scientific-computing) on CPython, install
`piko-science`, which includes `piko-np` as a dependency. Try the
[recipes for working with measurements](recipes.md#scientific-computing-on-cpython).
For [Parquet I/O](api.md#parquet-input-and-output), install `piko-parquet`.
Each extension installs its matching version of `piko-piko`.

From a source checkout, run `uv sync --locked` at the repository root
to install core and all extensions. Start Python with `uv run python`.
You can also [use the browser notebook](browser.md) without installing Python.

## Run a query in CPython

How much did each region earn? Each row below is an order. We want to
exclude pending orders and any payment whose total is unknown.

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
repository root. Mount `piko/src` read-only at `/data` so the sandbox can
import Piko. Pass input columns through `inputs` and return row dictionaries
to the host.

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
        host_path=Path.cwd() / 'piko/src', virtual_path='/data', mode='read-only'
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
