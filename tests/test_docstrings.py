"""Public runtime documentation for the Piko distributions."""

from inspect import isclass, isroutine

import piko.parquet as pq

import piko as pk
from piko import np, science


def _public_api():
    modules = (
        pk,
        pk.selectors,
        pq,
        np,
        np.exceptions,
        np.linalg,
        np.ma,
        np.random,
        science,
        science.cluster,
        science.cluster.hierarchy,
        science.cluster.vq,
        science.fft,
        science.integrate,
        science.interpolate,
        science.linalg,
        science.ndimage,
        science.optimize,
        science.signal,
        science.signal.windows,
        science.sparse,
        science.sparse.csgraph,
        science.sparse.linalg,
        science.spatial,
        science.spatial.distance,
        science.spatial.transform,
        science.special,
        science.stats,
        science.stats.contingency,
    )
    classes = set()
    for module in modules:
        yield module.__name__, module
        for name in getattr(module, "__all__", vars(module)):
            if name.startswith("_"):
                continue
            obj = getattr(module, name)
            if isclass(obj) and obj.__module__.startswith("piko"):
                classes.add(obj)
            elif isroutine(obj):
                yield f"{module.__name__}.{name}", obj

    # These public objects expose methods through private implementation types.
    expr = pk.col("n")
    frame = pk.DataFrame({"n": [1]})
    for obj in (
        expr.str,
        expr.dt,
        expr.list,
        expr.struct,
        frame["n"].struct,
        pk.when(True),
        pk.when(True).then(1),
        frame.lazy().group_by("n"),
        frame.rolling("n", period="1i"),
        np.maximum,
        np.minimum,
        np.r_,
        np.ones(1).flags,
        science.stats.binom,
        science.stats.poisson,
        science.stats.poisson(1.0),
        science.stats.beta,
        science.stats.gamma,
        science.stats.chi2,
        science.stats.expon,
        science.stats.f,
        science.stats.norm,
        science.stats.t,
        science.stats.t(5),
        science.stats.pearsonr([1, 2, 3], [3, 1, 2]),
        science.stats.ttest_1samp([1, 2, 3], 0),
    ):
        classes.add(type(obj))

    for cls in classes:
        yield cls.__name__, cls
        for name, member in vars(cls).items():
            if name.startswith("_") and not name.startswith("__"):
                continue
            if isroutine(member) or isinstance(member, property):
                yield f"{cls.__name__}.{name}", member


def test_public_docstrings():
    """Require each public callable and property to supply its own help."""
    # inspect.getdoc can silently substitute a base class's documentation.
    missing = sorted(
        name for name, obj in _public_api() if not (obj.__doc__ or "").strip()
    )
    assert not missing, missing
