"""Check scalar, broadcast and frozen distributions against SciPy."""

import numpy
import pytest
from piko.science import stats
from scipy import stats as reference

from piko import np


def check(actual, expected):
    if isinstance(actual, np.ndarray):
        assert actual.shape == expected.shape
        actual = actual.tolist()
    numpy.testing.assert_allclose(actual, expected, rtol=3e-10, atol=2e-14)


@pytest.mark.parametrize(
    "name,params",
    [
        ("norm", ()),
        ("t", (1,)),
        ("t", (3.4,)),
        ("t", (1000,)),
        ("gamma", (0.25,)),
        ("gamma", (2.75,)),
        ("expon", ()),
        ("chi2", (3,)),
        ("beta", (0.5, 1.5)),
        ("beta", (2, 5)),
        ("f", (7, 12)),
    ],
)
@pytest.mark.parametrize(
    "method", ["pdf", "logpdf", "cdf", "logcdf", "sf", "logsf", "ppf", "isf"]
)
def test_distributions(name, params, method):
    points = [-30, -10, -1, 0, 1, 7, 30, numpy.nan]
    if method in ("ppf", "isf"):
        points = [-1, 0, 1e-8, 0.01, 0.25, 0.5, 0.75, 0.99, 1, 2]
    if name == "f" and method == "isf":
        # SciPy forms 1-q internally. Compare an exactly representable
        # complement and check smaller tails directly via sf below.
        points[2] = 2**-26
    opts = {"loc": 1.5, "scale": 2.5}
    actual = getattr(stats, name)
    expected = getattr(reference, name)
    check(
        getattr(actual, method)(points, *params, **opts),
        getattr(expected, method)(points, *params, **opts),
    )
    check(
        getattr(actual(*params, **opts), method)(points),
        getattr(expected(*params, **opts), method)(points),
    )


@pytest.mark.parametrize("name", ["gamma", "chi2"])
def test_gamma_family(name):
    shape = numpy.array([[0.5], [1], [4], [100]])
    x = numpy.array([0.0, 1.0, 4.0, 100.0])
    frozen = getattr(stats, name)(shape)
    oracle = getattr(reference, name)(shape)
    for method in ("pdf", "logpdf", "cdf", "sf"):
        check(getattr(frozen, method)(x), getattr(oracle, method)(x))
    for method in ("mean", "var", "std", "median"):
        check(getattr(frozen, method)(), getattr(oracle, method)())
    for y, z in zip(
        frozen.stats(moments="mvsk"), oracle.stats(moments="mvsk"), strict=True
    ):
        check(y, z)
    for y, z in zip(frozen.interval(0.95), oracle.interval(0.95), strict=True):
        check(y, z)


@pytest.mark.parametrize("name", ["f", "beta"])
def test_two_shapes(name):
    a = numpy.array([[0.5], [1], [2], [3], [5]])
    b = numpy.array([1.0, 2.0, 4.0, 5.0, 8.0, 12.0])
    frozen = getattr(stats, name)(a, b)
    oracle = getattr(reference, name)(a, b)
    x = numpy.array([0.0, 0.1, 0.5, 0.99, 1.0, 2.0])
    for method in ("pdf", "logpdf", "cdf", "sf", "logcdf", "logsf"):
        check(getattr(frozen, method)(x), getattr(oracle, method)(x))
    for y, z in zip(
        frozen.stats(moments="mvsk"), oracle.stats(moments="mvsk"), strict=True
    ):
        check(y, z)
    for y, z in zip(frozen.interval(0.95), oracle.interval(0.95), strict=True):
        check(y, z)


def test_broadcast():
    df = numpy.array([[0.5], [1], [2], [3], [5], [100]])
    x = numpy.array([-1.0, 0.0, 1.0])
    check(stats.t.cdf(x, df), reference.t.cdf(x, df))
    for a, b in zip(
        stats.t.stats(df, moments="mvsk"),
        reference.t.stats(df, moments="mvsk"),
        strict=True,
    ):
        check(a, b)
    for name in ("mean", "std", "var", "median", "support"):
        check(
            getattr(stats.norm, name)(loc=2, scale=3),
            getattr(reference.norm, name)(loc=2, scale=3),
        )
    check(stats.norm.interval(0.95), reference.norm.interval(0.95))


@pytest.mark.parametrize("p", [1e-8, 1e-20, 1e-100, 1e-200])
def test_f_survival_quantile(p):
    x = stats.f.isf(p, 7, 12, loc=1.5, scale=2.5)
    assert reference.f.sf(x, 7, 12, loc=1.5, scale=2.5) == pytest.approx(
        p, abs=0, rel=1e-12
    )


def test_f_extreme_scaled_tails():
    # F(2, 1) has survival function 1 / sqrt(1 + 2*x).
    expected = 1e-154 / numpy.sqrt(2)
    assert stats.f.sf(1e308, 2, 1) == pytest.approx(expected, rel=1e-12, abs=0)
    assert stats.f.logsf(1e308, 2, 1) == pytest.approx(numpy.log(expected))
    assert stats.f.logcdf(1e308, 2, 1) == pytest.approx(
        -expected, rel=1e-12, abs=0
    )
    p = 1e-200
    x = stats.f.isf(p, 2, 1, scale=1e-200)
    assert x == pytest.approx(5e199, rel=1e-12)
    assert stats.f.sf(x, 2, 1, scale=1e-200) == pytest.approx(
        p, rel=1e-12, abs=0
    )
    y = stats.f.ppf(p, 1, 2, scale=1e200)
    assert y == pytest.approx(2e-200, rel=1e-12, abs=0)
    assert stats.f.cdf(y, 1, 2, scale=1e200) == pytest.approx(
        p, rel=1e-12, abs=0
    )


def test_tails():
    assert stats.norm.sf(12) == pytest.approx(
        reference.norm.sf(12), rel=1e-12, abs=0
    )
    assert stats.norm.logcdf(-1000) == pytest.approx(
        reference.norm.logcdf(-1000)
    )
    assert stats.t.sf(100, 30) == pytest.approx(
        reference.t.sf(100, 30), rel=1e-12, abs=0
    )
