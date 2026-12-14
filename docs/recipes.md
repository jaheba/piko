---
hide:
  - navigation
---

# Recipes

Each example runs independently. The first three work in Python and the
[browser notebook](browser.md). The [scientific computing examples](#scientific-computing-on-cpython)
use CPython and `piko-science`.

## Preserve IDs when reading CSV

An ID like `007` looks numeric. Set its type when reading the file so that
the zeros survive. Use `null_values` to distinguish a missing amount from zero.

```python
import piko as pk

csv = b"id,cents\n007,500\n012,NA\n"
payments = pk.read_csv(
    csv, schema_overrides={"id": pk.String}, null_values="NA"
)

assert payments.filter(pk.col("cents").is_null()).to_dicts() == [
    {"id": "012", "cents": None}
]
assert payments["id"].to_list() == ["007", "012"]
```

For a file on disk, replace `csv` with its path. See
[text input and output](api.md#text-input-and-output) for more options.

## Find orders without a payment

An anti join keeps rows on the left whose key has no match on the right.
A payment of zero still counts as a match.

```python
import piko as pk

orders = pk.DataFrame({"id": [1, 2, 3], "item": ["Tea", "Coffee", "Tea"]})
payments = pk.DataFrame({"id": [1, 3], "cents": [250, 0]})

missing = orders.join(payments, on="id", how="anti")
assert missing.to_dicts() == [{"id": 2, "item": "Coffee"}]
```

Use `how="left"` if you want to keep every order and add payment columns.
Multiple payments for one order then produce multiple rows.

## Compare each sale with its group

Use `group_by().agg()` for one row per item. To keep every sale, use
`over("item")` to put the group mean alongside each original value.

```python
import piko as pk

sales = pk.DataFrame({"item": ["Tea", "Coffee", "Tea"], "cups": [2, 1, 4]})
cups = pk.col("cups")
report = sales.with_columns(average=cups.mean().over("item"))

assert report.filter(cups > pk.col("average")).to_dicts() == [
    {"item": "Tea", "cups": 4, "average": 3.0}
]
```

The two tea sales average three cups. Coffee has only one sale, so it
equals its own average. See [window expressions](api.md#windows-and-ordered-expressions)
for calculations that also depend on row order.

## Scientific computing on CPython

These examples use the optional [scientific computing package](api.md#scientific-computing).
Install it with `python -m pip install piko-science`. It includes Piko and
its [array extension](api.md#numeric-arrays). Run each example in its own
CPython 3.14 or newer session.

### Rank the largest downloads

Take the eight files from the [satellite example](index.md). Pass a numeric
Series straight to `stats.rankdata`. The output has one entry per input row,
so you can attach it with `with_columns` before filtering.

```python
import piko as pk
from piko.science import stats

files = pk.DataFrame({
    "satellite": ["A", "B", "A", "A", "B", "A", "B", "A"],
    "mb": [2, 8, 3, 1, 6, 2, 7, 4],
})
rank = stats.rankdata(-files["mb"].to_numpy(), method="dense")
largest = files.with_columns(rank=rank).filter(pk.col("rank") <= 2)

assert largest.rows() == [("B", 8, 1.0), ("B", 7, 2.0)]
```

Negating the sizes puts the largest file first. With dense ranks, both
2 MB files share a rank and the next distinct size gets the next integer.

### Estimate a sensor reading between samples

A sensor recorded temperatures at irregular intervals. Use a shape-preserving
cubic interpolator for the missing minutes. With `extrapolate=False`, queries
outside the observation period produce NaN. Sort the times and resolve
duplicate timestamps before fitting.

```python
import math
import piko as pk
from piko import np
from piko.science import interpolate

samples = pk.DataFrame({
    "minute": [0, 2, 5, 6],
    "degrees": [18.0, 19.0, 22.0, 21.0],
})
curve = interpolate.PchipInterpolator(
    samples["minute"], samples["degrees"], extrapolate=False
)
minutes = np.arange(7)
report = pk.DataFrame({"minute": minutes, "degrees": curve(minutes)})

assert 19.0 < report["degrees"][3] < 22.0
assert report["degrees"][5] == 22.0
assert math.isnan(curve(7))
```

Fit once and reuse `curve` for several query grids. A regular grid helps
when comparing sensors that reported at different times.

### Find the nearest weather station

For each reading, find the nearest station and its distance. Coordinates
are in kilometers on a flat local map. The tree uses one point per row.
Keep the station names in the same order as the indexed coordinates.

```python
import piko as pk
from piko.science.spatial import KDTree

stations = pk.DataFrame({
    "name": ["Hill", "Lake", "Park"],
    "east": [0, 4, 8],
    "north": [0, 3, 1],
})
readings = pk.DataFrame({"east": [0, 5], "north": [1, 3]})
tree = KDTree(stations.select("east", "north").to_numpy())
km, index = tree.query(readings.to_numpy())
names = [stations["name"][i] for i in index.tolist()]
report = readings.with_columns(station=pk.Series("station", names), km=km)

assert report.rows() == [(0, 1, "Hill", 1.0), (5, 3, "Lake", 1.0)]
```

Reuse the tree across batches. If you set `distance_upper_bound`, check
for infinite distances before indexing. A missing neighbor has index
`tree.n`, one past the last station.

### Detect peaks in a measurement series

Peak indices refer to positions in the input vector. Use the same positions
to retrieve timestamps, even when the timestamps have gaps. Here each
selected peak must stand at least three units above its surrounding baseline.

```python
import piko as pk
from piko.science import signal

samples = pk.DataFrame({
    "second": [0, 2, 3, 5, 6, 9, 10],
    "value": [1, 5, 1, 2, 1, 7, 1],
})
positions, info = signal.find_peaks(samples["value"], prominence=3)
events = pk.DataFrame({
    "second": samples["second"].to_numpy()[positions],
    "prominence": info["prominences"],
})

assert events.rows() == [(2, 4.0), (9, 6.0)]
```

The optional `distance` argument counts samples. For a minimum separation
in seconds, use a regular sampling interval or check the timestamps of
the returned peaks.
