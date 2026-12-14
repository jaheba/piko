# piko.science

`piko-science` implements a subset of the SciPy API in pure Python for
CPython 3.14 and newer. It installs matching versions of `piko-np` and
`piko-piko`. NumPy and SciPy are only needed for development comparisons.

Install with `python -m pip install piko-science`. The
[scientific computing recipes](https://jaheba.github.io/piko/recipes/#scientific-computing-on-cpython)
show how to use numeric Series and add results to a dataframe.

```python
from piko import np
from piko.science import signal, stats

samples = np.array([0, 2, 0, 1, 0, 5, 0])
peaks, info = signal.find_peaks(samples, prominence=2)
assert peaks.tolist() == [1, 5]
assert info["prominences"].tolist() == [2.0, 5.0]
assert stats.rankdata(samples[peaks]).tolist() == [1.0, 2.0]
```

See the [API reference](https://jaheba.github.io/piko/api/#scientific-computing)
for supported functions and limitations.

From the workspace root, run `uv sync --locked` for development or
`uv build --package piko-science` to build the distribution. Run
`uv run --locked python benchmarks/science.py` to measure the kernels.

---

NumPy is a trademark of NumFOCUS. SciPy is a trademark of Enthought, Inc.
Piko is an independent project.
