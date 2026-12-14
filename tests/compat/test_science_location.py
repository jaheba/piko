"""Cross-check location-scale distributions and their small tails."""

import math

import numpy
import pytest
from piko.science import stats
from scipy import stats as reference

from piko import np


@pytest.mark.parametrize(
    "name",
    [
        "uniform",
        "cauchy",
        "laplace",
        "logistic",
        "gumbel_r",
        "gumbel_l",
        "rayleigh",
        "halfnorm",
    ],
)
@pytest.mark.parametrize(
    "method", ["pdf", "logpdf", "cdf", "sf", "logcdf", "logsf", "ppf", "isf"]
)
def test_location_family(name, method):
    args = {"loc": [-1.0, 0.0, 1.0], "scale": [1.25, 1.0, 0.75]}
    law = getattr(stats, name)(**args)
    expected = getattr(reference, name)(**args)
    x = [-5, -1, 0, 0.001, 0.25, 0.5, 0.9, 1, 1.75, 2, 7, math.nan]
    points = [[v] for v in x]
    actual = getattr(law, method)(np.array(points))
    with numpy.errstate(all="ignore"):
        result = getattr(expected, method)(points)
    numpy.testing.assert_allclose(
        actual.tolist(), result, rtol=2e-12, atol=2e-14
    )


@pytest.mark.parametrize(
    "name",
    [
        "uniform",
        "cauchy",
        "laplace",
        "logistic",
        "gumbel_r",
        "gumbel_l",
        "rayleigh",
        "halfnorm",
    ],
)
def test_location_moments(name):
    law = getattr(stats, name)(2, 3)
    expected = getattr(reference, name)(2, 3)
    numpy.testing.assert_allclose(
        law.stats(moments="mvsk"), expected.stats(moments="mvsk")
    )
    numpy.testing.assert_allclose(law.interval(0.9), expected.interval(0.9))
    assert law.support() == expected.support()
    invalid = getattr(stats, name)(scale=0)
    for result in (
        invalid.mean(),
        invalid.cdf(1),
        invalid.ppf(0.5),
        invalid.pdf(0),
    ):
        assert math.isnan(result)


@pytest.mark.parametrize(
    "name",
    [
        "laplace",
        "logistic",
        "gumbel_l",
        "gumbel_r",
        "rayleigh",
        "halfnorm",
        "cauchy",
    ],
)
def test_small_tail_roundtrip(name):
    law = getattr(stats, name)
    for p in (1e-300, 1e-20, 1e-10):
        assert law.logsf(law.isf(p)) == pytest.approx(math.log(p), abs=2e-12)
        assert law.logcdf(law.ppf(p)) == pytest.approx(math.log(p), abs=2e-12)


def test_underflowed_tails():
    assert stats.gumbel_r.logsf(1000) == -1000
    assert stats.laplace.logcdf(-1000) == -1000 - math.log(2)
    assert stats.rayleigh.logcdf(1e-300) == 2 * math.log(1e-300) - math.log(2)
    assert stats.halfnorm.logsf(50) == pytest.approx(-1254.13821395886)
    assert stats.cauchy.logpdf(1e250) == pytest.approx(
        -math.log(math.pi) - 500 * math.log(10)
    )
