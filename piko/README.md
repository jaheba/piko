# Piko

Piko is a pure-Python dataframe library for CPython and Monty. The
`piko-piko` distribution provides `import piko` with no runtime dependencies.

```sh
python -m pip install piko-piko
```

```python
import piko as pk

orders = pk.DataFrame({"team": ["A", "B", "A"], "units": [2, 1, 3]})
totals = orders.group_by("team").agg(units=pk.col("units").sum()).sort("team")
assert totals.rows() == [("A", 5), ("B", 1)]
```

Install [piko-np](https://github.com/jaheba/piko/tree/main/piko-np) for
numeric arrays on CPython or
[piko-parquet](https://github.com/jaheba/piko/tree/main/piko-parquet) for
Parquet I/O on both runtimes.

From the repository root, run `uv sync --locked` to install the workspace
or `uv build --package piko-piko` to build core alone. For Monty, mount
`piko/src` read-only at `/data`.

[Usage guide](https://jaheba.github.io/piko/usage/) ·
[API reference](https://jaheba.github.io/piko/api/) ·
[Interactive notebook](https://jaheba.github.io/piko/notebook/)
