# Piko

[![PyPI version](https://img.shields.io/pypi/v/piko-piko)](https://pypi.org/project/piko-piko/)
[![Requires Python 3.14 or newer](https://img.shields.io/badge/python-3.14%2B-blue)](https://pypi.org/project/piko-piko/#data)
[![Tests on main](https://github.com/jaheba/piko/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/jaheba/piko/actions/workflows/tests.yml?query=branch%3Amain)
[![Documentation](https://img.shields.io/badge/docs-API_reference-blue)](https://jaheba.github.io/piko/api/)

Piko is a zero-dependency pure-Python dataframe library. It implements a subset of the [Polars](https://docs.pola.rs/) eager and lazy APIs and targets sandboxed environments like [Monty](https://github.com/pydantic/monty).

## Install

Use Python 3.14 or newer. Install the core library with `python -m pip install piko-piko`.
Each optional package installs the matching core version automatically.

| Package | Features | Runtime |
| --- | --- | --- |
| `piko-piko` | DataFrames, Series and lazy queries | CPython and Monty |
| `piko-np` | Numeric arrays and dataframe conversions | CPython |
| `piko-science` | Statistics, dense and sparse linear algebra, signal and image processing, interpolation, integration, clustering, distances, special functions and optimization | CPython |
| `piko-parquet` | Parquet reads, writes and lazy scans | CPython and Monty |

To install all four together, run `python -m pip install piko-science piko-parquet`.
For Monty, see the [mount instructions](https://jaheba.github.io/piko/usage/#run-a-query-in-monty).

## Example

Filter paid orders and total revenue by country.

```python
import piko as pk

orders = pk.from_dicts(
    [
        {"country": "GB", "status": "paid", "amount_cents": 1_200},
        {"country": "DE", "status": "refunded", "amount_cents": 5_000},
        {"country": "GB", "status": "paid", "amount_cents": 1_500},
        {"country": "DE", "status": "paid", "amount_cents": 900},
    ]
)

revenue = (
    orders.filter(pk.col("status").eq("paid"))
    .group_by("country")
    .agg(revenue_cents=pk.col("amount_cents").sum())
    .sort("revenue_cents", descending=True)
)

assert revenue.to_dicts() == [
    {"country": "GB", "revenue_cents": 2_700},
    {"country": "DE", "revenue_cents": 900},
]
```

Start a [lazy query](https://jaheba.github.io/piko/api/#lazy-queries) with `orders.lazy()`,
`pk.LazyFrame(data)` or `pk.scan_csv(path)`. Use `collect_schema()` to inspect
the output types and `collect()` to get a dataframe. With declared column
types, Piko can stream grouped CSV reductions and sorted previews in batches.
Pass an ordered list of paths to `pk.scan_csv` to process partitioned data.

## Numeric arrays on CPython

The optional [piko-np](https://github.com/jaheba/piko/tree/main/piko-np)
distribution provides [`piko.np`](https://jaheba.github.io/piko/api/#numeric-arrays) for
small multidimensional arrays, broadcasting and statistics. The array
implementation is pure Python and works without installing NumPy.

```python
import piko as pk
from piko import np

frame = pk.DataFrame({"x": [1, 4, 9]})
y = np.sqrt(frame["x"]) * 2 + 1
result = frame.with_columns(y=y).filter(y > 3)
assert result.rows() == [(4, 5.0), (9, 7.0)]
```

## Scientific computing on CPython

The optional [piko-science](piko-science) package implements a
[subset of the SciPy API](https://jaheba.github.io/piko/api/#scientific-computing)
using Piko arrays. It installs `piko-np` automatically.

```python
from piko import np
from piko.science import signal, stats

samples = np.array([0, 2, 0, 1, 0, 5, 0])
peaks, info = signal.find_peaks(samples, prominence=2)
assert peaks.tolist() == [1, 5]
assert info["prominences"].tolist() == [2.0, 5.0]
assert stats.rankdata(samples[peaks]).tolist() == [1.0, 2.0]
```

## Dataframe operations

- **Build and inspect tables.** Construct a frame from column lists or row
  dictionaries, or read CSV and JSON. Inspect column names, data types, and the frame’s shape.
  Use bracket indexing to access rows, cells, or typed Series. Columns can
  contain scalars, lists, typed structs, and nulls.
- **Transform rows and columns.** Compute columns with `select()` and
  `with_columns()`, filter rows with expressions or Boolean masks, and sort stably by one or
  more computed keys. Use expressions to clean strings, dates, lists, and missing values.
- **Combine data.** Stack batches or columns with `concat()`, match records with
  `join()` or `join_asof()`, and reshape with `pivot()`, `unpivot()`, and `explode()`.
- **Summarize and export.** Aggregate over a whole frame or by group, then
  broadcast group results with `over()`, calculate rolling statistics, or
  aggregate over calendar and elapsed-time windows.
  Export rows as Python values, CSV, or JSON.
- **Read and write Parquet.** The optional [piko-parquet](https://github.com/jaheba/piko/tree/main/piko-parquet)
  distribution provides `piko.parquet` for lazy scans, nested lists, structs, maps, decimals, binary
  columns and nanosecond timestamps on CPython and Monty. See the [Parquet API](https://jaheba.github.io/piko/api/#parquet-input-and-output).

The usage guide shows how to run Piko on CPython and how to mount it in a
Monty session. The API reference covers supported types, expressions, and
method options. [Usage guide](https://jaheba.github.io/piko/usage/) ·
[API reference](https://jaheba.github.io/piko/api/) ·
[Interactive notebook](https://jaheba.github.io/piko/notebook/)

## Develop from a checkout

Run `uv sync --locked` from the repository root to install all four
workspace members and the development tools. Run `uv run --locked pytest`
to test them together.

| Distribution | Source | Import |
| --- | --- | --- |
| `piko-piko` | [piko/src/piko](piko/src/piko) | `import piko as pk` |
| `piko-np` | [piko-np/src/piko/np](piko-np/src/piko/np) | `from piko import np` |
| `piko-science` | [piko-science/src/piko/science](piko-science/src/piko/science) | `from piko.science import stats, signal` |
| `piko-parquet` | [piko-parquet/src/piko/parquet](piko-parquet/src/piko/parquet) | `import piko.parquet as pq` |

Use `uv build --all-packages` to build all distributions or
`uv build --package piko-piko` to build only core.

Both ty and Pyright need all four packages under the same `piko/` directory.
To check the stubs from a checkout without changing your editable environment,
run the following command. The fresh build picks up edits to `.pyi` files.

```sh
uv run --locked --isolated --no-editable --no-cache --no-dev --with ty ty check \
  piko/src/piko/*.pyi piko-*/src/piko/*/*.pyi piko-science/src/piko/science/*/*.pyi tests/test_typing.py examples/*.py
```

## Preview the documentation

Build the notebook assets and serve the full site from the repository root.

```sh
npm ci --prefix examples/notebook
npm run build:docs --prefix examples/notebook
uvx --from mkdocs==1.6.1 --with pymdown-extensions==10.21.3 --with pygments mkdocs serve
```

Open [the local preview](http://127.0.0.1:8000/piko/). Rebuild the notebook assets after changing the notebook or its bundled Python sources.

---

NumPy is a trademark of NumFOCUS. SciPy is a trademark of Enthought, Inc.
Piko is an independent project.
