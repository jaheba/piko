"""Cross-check row summaries, k-statistics and trimmed reductions."""

import warnings

import numpy as np
import pytest
from piko.science import stats
from scipy import stats as ref

from piko import np as pnp


def close(x, y):
    if isinstance(x, pnp.ndarray):
        assert x.shape == y.shape
        x = x.tolist()
    np.testing.assert_allclose(
        x, y, rtol=1.0e-11, atol=1.0e-12, equal_nan=True
    )


@pytest.mark.parametrize("axis", [None, 0, 1, -1])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("policy", ["propagate", "omit", "raise"])
def test_summary(axis, bias, policy):
    x = np.random.default_rng(42).normal(size=(6, 7, 8))
    if policy != "raise":
        x[0, 0, 0] = np.nan
    a = stats.describe(x.tolist(), axis=axis, bias=bias, nan_policy=policy)
    b = ref.describe(x, axis=axis, bias=bias, nan_policy=policy)
    close(a.nobs, b.nobs)
    close(a.minmax[0], b.minmax[0])
    close(a.minmax[1], b.minmax[1])
    for u, v in zip(a[2:], b[2:], strict=True):
        close(u, v)


@pytest.mark.parametrize("axis", [None, 0, 1, -1])
@pytest.mark.parametrize("name", ["kstat", "kstatvar"])
@pytest.mark.parametrize("keep", [False, True])
def test_cumulants(axis, name, keep):
    data = np.random.default_rng(42).normal(size=(8, 9))
    data[2, 3] = np.nan
    for n in range(1, 5 if name == "kstat" else 3):
        opts = {"axis": axis, "n": n, "keepdims": keep, "nan_policy": "omit"}
        close(
            getattr(stats, name)(data.tolist(), **opts),
            getattr(ref, name)(data, **opts),
        )


@pytest.mark.parametrize("axis", [None, 0, 1, -1])
@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("policy", ["propagate", "omit"])
def test_mode(axis, keep, policy):
    data = np.array(
        [[np.nan, np.nan, 2, 1], [1, 1, 3, 3], [np.nan, 1, 2, 3], [4, 2, 3, 1]]
    )
    opts = {"axis": axis, "keepdims": keep, "nan_policy": policy}
    a, b = stats.mode(data.tolist(), **opts), ref.mode(data, **opts)
    close(a.mode, b.mode)
    close(a.count, b.count)


@pytest.mark.parametrize("axis", [None, 0, 1, -1, (0, 2)])
@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("policy", ["propagate", "omit"])
def test_trimmed(axis, keep, policy):
    data = (
        np.random.default_rng(42).integers(-4, 8, size=(9, 7, 8)).astype(float)
    )
    data[2, 1, 3] = np.nan
    opts = {"keepdims": keep, "nan_policy": policy}
    for name in ["tmin", "tmax", "tmean", "tsem", "tstd", "tvar"]:
        args = (
            [-3 if name == "tmin" else 6, axis, False]
            if name in ("tmin", "tmax")
            else [(-2, 6), (False, True), axis]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            b = getattr(ref, name)(data, *args, **opts)
        close(getattr(stats, name)(data.tolist(), *args, **opts), b)


@pytest.mark.parametrize("axis", [None, 0, 1, -1])
def test_trimtails(axis):
    data = np.random.default_rng(42).integers(-4, 8, size=(12, 13))
    for f, kw in [
        ("trimboth", {}),
        ("trim1", {"tail": "right"}),
        ("trim1", {"tail": "left"}),
    ]:
        actual = getattr(stats, f)(data.tolist(), 0.25, axis=axis, **kw)
        expected = getattr(ref, f)(data, 0.25, axis=axis, **kw)
        close(actual, np.sort(expected, axis=axis))


def test_summary_edge_cases():
    assert stats.mode([3, 5, 4, 1]).mode == 1
    assert stats.mode([1, np.nan, np.nan]).count == 2
    assert stats.mode([]).count == 0
    assert stats.tmin([[0, 1], [2, 3]], lowerlimit=1).dtype == "int64"
    assert stats.describe([1.0, 2.0, 3.0]).variance == pytest.approx(1.0)
    for f in [stats.mode, stats.describe, stats.kstat, stats.tmean]:
        with pytest.raises(ValueError):
            f([1.0, np.nan], nan_policy="raise")
    with pytest.raises(ValueError):
        stats.describe([])
    with pytest.raises(ValueError):
        stats.tmin([[0, np.nan], [3, 4]], 2, axis=1, nan_policy="omit")
    with pytest.raises(ValueError):
        stats.tmin([1.0, 2.0, 3.0], 4.0)
    with pytest.raises(ValueError):
        stats.kstat([1, 2], 5)
    with pytest.raises(ValueError):
        stats.trim1([1, 2], 0.1, "bad")
    with pytest.raises(ValueError):
        stats.trimboth([1, 2], 1.0)
