"""Check exact tests and goodness-of-fit probabilities against SciPy."""

import numpy
import pytest
from piko.science import stats
from scipy import stats as reference


@pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
@pytest.mark.parametrize(
    "k,n",
    [
        (0, 1),
        (1, 1),
        (1, 9),
        (3, 12),
        (6, 12),
        (8, 11),
        (0, 100),
        (100, 100),
        (137, 1000),
        (50200, 100000),
    ],
)
def test_binomial(k, n, alternative):
    for p in (0, 0.01, 0.25, 0.5, 0.7, 1):
        result = stats.binomtest(k, n, p, alternative)
        expected = reference.binomtest(k, n, p, alternative)
        assert result.statistic == expected.statistic
        assert result.pvalue == pytest.approx(
            expected.pvalue, rel=1e-10, abs=1e-290
        )
    for method in ("exact", "wilson", "wilsoncc"):
        numpy.testing.assert_allclose(
            result.proportion_ci(0.95, method),
            expected.proportion_ci(0.95, method),
            rtol=1e-10,
            atol=2e-12,
        )


@pytest.mark.parametrize(
    "name",
    [
        "pearson",
        "log-likelihood",
        "freeman-tukey",
        "mod-log-likelihood",
        "neyman",
        "cressie-read",
        0.5,
    ],
)
@pytest.mark.parametrize("axis", [None, 0, -1])
def test_divergence(name, axis):
    observed = numpy.random.default_rng(42).integers(1, 10, (7, 8))
    target = numpy.ones_like(observed) * observed.mean(
        axis=axis, keepdims=True
    )
    for expected in (target, None):
        actual = stats.power_divergence(
            observed, expected, ddof=1, axis=axis, lambda_=name, keepdims=True
        )
        oracle = reference.power_divergence(
            observed, expected, ddof=1, axis=axis, lambda_=name, keepdims=True
        )
        for a, b in zip(actual, oracle, strict=True):
            numpy.testing.assert_allclose(
                a.tolist(), b, rtol=1e-12, atol=1e-14
            )


@pytest.mark.parametrize("policy", ["propagate", "omit"])
def test_chisquare(policy):
    data = numpy.array([[8, 6, 7, 5], [3, 0, numpy.nan, 9]])
    result = stats.chisquare(data, axis=1, nan_policy=policy)
    expected = reference.chisquare(data, axis=1, nan_policy=policy)
    numpy.testing.assert_allclose(
        result.statistic.tolist(), expected.statistic
    )
    numpy.testing.assert_allclose(result.pvalue.tolist(), expected.pvalue)


def test_errors():
    with pytest.raises(ValueError):
        stats.binomtest(-1, 5)
    with pytest.raises(ValueError):
        stats.chisquare([2, 4, 8], [1, 1, 1])
    with pytest.raises(ValueError):
        stats.power_divergence([1, 2], lambda_="invalid")


@pytest.mark.parametrize("power", [0, 1, -1, -2, -0.5, 2 / 3])
@pytest.mark.parametrize(
    "a,b", [([0, 5], [2, 3]), ([1, 4], [0, 5]), ([0, 1], [0, 1])]
)
def test_zero_frequencies(a, b, power):
    with numpy.errstate(all="ignore"):
        expected = reference.power_divergence(a, b, lambda_=power)
    actual = stats.power_divergence(a, b, lambda_=power)
    numpy.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
