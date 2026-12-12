# piko.np

The `piko-np` distribution provides `piko.np`, a pure-Python subset of the
NumPy array API for CPython 3.14 and newer. Its only runtime dependency is
the matching version of `piko-piko`. NumPy is optional.

```sh
python -m pip install piko-np
```

```python
import piko as pk
from piko import np

points = pk.DataFrame({"x": [3, 5], "y": [4, 12]})
distance = np.linalg.norm(points.to_numpy(), axis=1)
assert distance.tolist() == [5.0, 13.0]
assert points.with_columns(distance=distance).rows() == [(3, 4, 5.0), (5, 12, 13.0)]
```

See the [numeric array reference](https://jaheba.github.io/piko/api/#numeric-arrays)
for supported operations, dtypes and conversions between tables and arrays.

From the repository root, run `uv sync --locked` to install the workspace
or `uv build --package piko-np` to build this distribution alone.
