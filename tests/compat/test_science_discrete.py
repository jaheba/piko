"""Check discrete masses, tails, moments and integer quantile selection."""

import numpy
import pytest
from piko.science import stats
from scipy import stats as reference
from scipy.special import logsumexp


@pytest.mark.parametrize(
    "name,params",
    [
        ("poisson", (0.0,)),
        ("poisson", (2.25,)),
        ("poisson", (1200.0,)),
        ("binom", (0, 0.2)),
        ("binom", (20, 0.0)),
        ("binom", (10, 1.0)),
        ("binom", (25, 0.3)),
        ("binom", (10000, 0.15)),
    ],
)
@pytest.mark.parametrize(
    "method", ["pmf", "logpmf", "cdf", "sf", "logcdf", "logsf", "ppf", "isf"]
)
def test_discrete(name, params, method):
    points = [-3, -2, -1, 0, 1.5, 2, 4, 8, 19, 32.2, 1100, 1500, numpy.nan]
    if method in ("ppf", "isf"):
        points = [-1, 0, 1e-8, 0.01, 0.1, 0.35, 0.5, 0.9, 0.99, 1.0, 2.0]
    actual = getattr(stats, name)
    expected = getattr(reference, name)
    target = getattr(expected, method)(points, *params, loc=-2)
    if method in ("logcdf", "logsf"):
        # Some SciPy discrete log tails underflow before taking logs.
        # Independently sum the probability masses in log space.
        for i in numpy.flatnonzero(numpy.isneginf(target)):
            count = int(numpy.floor(points[i])) + 2
            if method == "logcdf":
                indices = numpy.arange(count + 1)
            else:
                # The only nonempty upper tails here have mean 2.25.
                indices = numpy.arange(count + 1, count + 201)
            target[i] = logsumexp(expected.logpmf(indices, *params))
    result = getattr(actual, method)(points, *params, loc=-2)
    frozen = getattr(actual(*params, loc=-2), method)(points)
    for value in (result, frozen):
        numpy.testing.assert_allclose(
            value.tolist(), target, rtol=3e-10, atol=1e-14
        )


@pytest.mark.parametrize(
    "name,params",
    [
        ("poisson", ([0.3, 1.0, 2.0, 50.0],)),
        ("binom", ([[3], [5]], [0.2, 0.5, 0.7])),
    ],
)
def test_summaries(name, params):
    actual = getattr(stats, name)(*params, loc=2)
    expected = getattr(reference, name)(*params, loc=2)
    for method in ("support", "stats", "interval"):
        args = {
            "stats": {"moments": "mvsk"},
            "interval": {"confidence": 0.95},
        }.get(method, {})
        for result, target in zip(
            getattr(actual, method)(**args),
            getattr(expected, method)(**args),
            strict=True,
        ):
            numpy.testing.assert_allclose(result.tolist(), target, atol=1e-14)
    for method in ("mean", "std", "var", "median"):
        numpy.testing.assert_allclose(
            getattr(actual, method)().tolist(), getattr(expected, method)()
        )


@pytest.mark.parametrize(
    "name,params",
    [
        ("binom", (1000000, 0.4)),
        ("binom", (10, 0.5)),
        ("binom", (10000, 0.9999)),
        ("poisson", (888888.0,)),
        ("poisson", (1.5,)),
    ],
)
@pytest.mark.parametrize("method", ["ppf", "isf"])
def test_batch_quantile(name, params, method):
    distribution = getattr(stats, name)(*params, loc=-2)
    oracle = getattr(reference, name)(*params, loc=-2)
    q = numpy.random.default_rng(42).random((16, 16))
    actual = getattr(distribution, method)(q)
    numpy.testing.assert_array_equal(
        actual.tolist(), getattr(oracle, method)(q)
    )
    # The table must fall back to direct probabilities near jumps.
    cdf = numpy.array(distribution.cdf(actual).tolist())
    probabilities = numpy.concatenate(
        [cdf, numpy.nextafter(cdf, 1), numpy.nextafter(cdf, 0)]
    ).ravel()
    f = getattr(distribution, method)
    numpy.testing.assert_array_equal(
        f(probabilities).tolist(), [f(float(p)) for p in probabilities]
    )


def test_parameters():
    n = [0, 5, -2, 2.5, 20]
    p = [0.1, 0.4, 0.1, 0.2, 1.1]
    numpy.testing.assert_allclose(
        stats.binom.pmf(1, n, p).tolist(), reference.binom.pmf(1, n, p)
    )
    assert numpy.isnan(stats.poisson.cdf(2, -1))
    assert stats.binom.pmf(2.5, n=10, p=0.1) == 0
    assert stats.poisson(mu=1.5).pmf(0) == pytest.approx(numpy.exp(-1.5))
