"""Conditional Gaussian probabilities and near-degenerate intervals."""

import math

import numpy
import pytest
from piko.science import stats
from scipy import stats as reference


@pytest.mark.parametrize(
    "a,b",
    [
        (-2, 3),
        (-math.inf, 1),
        (0, math.inf),
        (-math.inf, math.inf),
        (1.2, 3.8),
        (30, 31),
        (-12, -10),
    ],
)
@pytest.mark.parametrize(
    "method", ["cdf", "logcdf", "sf", "logsf", "pdf", "logpdf", "ppf", "isf"]
)
def test_truncated(a, b, method):
    law = stats.truncnorm(a, b, loc=-2, scale=3)
    ref = reference.truncnorm(a, b, loc=-2, scale=3)
    x = [
        -50,
        -33,
        -32,
        -31,
        -10,
        -2,
        -1,
        0,
        1,
        7,
        88,
        89,
        90,
        91,
        92,
        math.nan,
    ]
    if method in ("ppf", "isf"):
        x = [-1, 0, 1e-25, 0.01, 0.2, 0.5, 0.8, 0.99999, 1, 2, math.nan]
    with numpy.errstate(all="ignore"):
        expected = getattr(ref, method)(x)
        if method == "isf":
            # Reflection avoids SciPy 1.18 losing the 1e-25 tail in isf.
            expected[2] = -reference.truncnorm(-b, -a, loc=2, scale=3).ppf(
                x[2]
            )
    numpy.testing.assert_allclose(
        getattr(law, method)(x).tolist(), expected, rtol=3e-11, atol=2e-12
    )


@pytest.mark.parametrize(
    "a,b,expected",
    [
        (
            99,
            100,
            (
                99.01009894993145,
                0.00010196799689116454,
                1.9993885347974716,
                5.995109897777586,
                -3.5953238329205366,
            ),
        ),
        (
            40,
            41,
            (
                40.02496884720726,
                0.0006226683785913863,
                1.9962767079431354,
                5.970273558530407,
                -2.690126536403841,
            ),
        ),
        (
            1,
            1 + 1e-8,
            (
                1.000000005,
                8.333333232042151e-18,
                3.4641016114052856e-09,
                -1.2,
                -18.420680750029838,
            ),
        ),
        (
            -0.2,
            0.2,
            (
                0.0,
                0.013262358030967614,
                0.0,
                -1.1945070191897145,
                -0.916308464367447,
            ),
        ),
    ],
)
def test_local_coordinates(a, b, expected):
    # Independent integration of centered powers with 60 decimal digits.
    dist = stats.truncnorm(a, b)
    values = (*dist.stats(moments="mvsk"), dist.entropy())
    for actual, ref in zip(values, expected, strict=True):
        assert actual == pytest.approx(
            ref, rel=3e-12, abs=3e-15 if ref == expected[2] else 0
        )
    for p in (0.01, 0.4, 0.5, 0.99):
        t = dist.ppf(p)
        assert a <= t <= b
        assert dist.cdf(t) == pytest.approx(
            p, abs=3e-12 + math.ulp(t) * dist.pdf(t)
        )


def test_truncated_tails():
    for a in (-math.inf, 0, 1.3, 40):
        dist = stats.truncnorm(a, math.inf)
        assert dist.logsf(dist.isf(1e-250)) == pytest.approx(
            math.log(1e-250), abs=1e-11
        )


def test_truncnorm_sampling():
    law = stats.truncnorm([-1, 1], [1, 2], loc=3, scale=2)
    draws = law.rvs((100, 2), random_state=42)
    assert numpy.all(
        (numpy.asarray(draws.tolist()) >= [1, 5])
        & (numpy.asarray(draws.tolist()) <= [5, 7])
    )
    assert stats.truncnorm(-math.inf, math.inf).entropy() == pytest.approx(
        stats.norm.entropy()
    )
    invalid = stats.truncnorm(1, 1)
    for val in (
        invalid.mean(),
        invalid.ppf(0.5),
        invalid.sf(0),
        invalid.pdf(0),
        invalid.entropy(),
    ):
        assert math.isnan(val)
    with pytest.raises(ValueError):
        invalid.rvs()
