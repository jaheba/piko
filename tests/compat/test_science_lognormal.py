"""Lognormal reference values and tails outside the normal range."""

import math

import numpy
import pytest
from piko.science import stats
from scipy import stats as reference


@pytest.mark.parametrize(
    "method", ["pdf", "logpdf", "cdf", "sf", "logcdf", "logsf", "ppf", "isf"]
)
def test_lognorm(method):
    params = {"s": [0.05, 0.7, 2.1], "loc": 0.1, "scale": 2.5}
    x = [
        [v]
        for v in [-1, 0, 0.1, 0.2, 0.5, 0.9, 1, 1.1, 2.6, math.inf, math.nan]
    ]
    with numpy.errstate(all="ignore"):
        expected = getattr(reference.lognorm(**params), method)(x)
    actual = getattr(stats.lognorm(**params), method)(x)
    numpy.testing.assert_allclose(
        actual.tolist(), expected, rtol=3e-13, atol=2e-15
    )


@pytest.mark.parametrize("s", [0.001, 0.5, 1.5, 4])
def test_log_moments(s):
    law = stats.lognorm(s, loc=2, scale=3)
    expected = reference.lognorm(s, loc=2, scale=3)
    numpy.testing.assert_allclose(
        law.stats(moments="mvsk"), expected.stats(moments="mvsk"), rtol=2e-10
    )
    assert law.support() == (2, math.inf)


def test_log_coordinates():
    assert stats.lognorm(1e-200, scale=1e200).var() == 1
    assert stats.lognorm(1e-12).stats(moments="k") == pytest.approx(
        16e-24, abs=1e-37
    )
    assert stats.lognorm(20, scale=1e-200).var() == pytest.approx(
        math.exp(800 - 400 * math.log(10)), rel=1e-12, abs=0
    )
    law = stats.lognorm(100, scale=1e-200)
    assert law.isf(law.sf(1e200)) == pytest.approx(1e200, rel=1e-12)
    assert math.isnan(stats.lognorm(-1).pdf(1))
