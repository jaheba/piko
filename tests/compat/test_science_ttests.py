"""Check real Student tests against SciPy, including interval endpoints."""

import numpy
import pytest
from piko.science import stats
from scipy import stats as reference

from piko import np


def check(actual, expected):
    if isinstance(actual, np.ndarray):
        assert actual.shape == expected.shape
        actual = actual.tolist()
    numpy.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-13)


@pytest.mark.parametrize(
    "name,options",
    [
        ("ttest_1samp", {}),
        ("ttest_rel", {}),
        ("ttest_ind", {}),
        ("ttest_ind", {"equal_var": False}),
        ("ttest_ind", {"trim": 0.2, "equal_var": False}),
    ],
)
@pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
@pytest.mark.parametrize("axis", [None, 0, -1])
@pytest.mark.parametrize("policy", ["propagate", "omit"])
def test_ttest(name, options, alternative, axis, policy):
    rng = numpy.random.default_rng(42)
    x, y = rng.normal(size=(2, 10, 14))
    x[1, 2] = numpy.nan
    y[8, 3] = numpy.nan
    args = (x, 0.3) if name == "ttest_1samp" else (x, y)
    kwargs = dict(
        options,
        axis=axis,
        alternative=alternative,
        nan_policy=policy,
        keepdims=True,
    )
    actual = getattr(stats, name)(*args, **kwargs)
    expected = getattr(reference, name)(*args, **kwargs)
    check(actual.statistic, expected.statistic)
    check(actual.pvalue, expected.pvalue)
    check(actual.df, expected.df)
    for result, target in zip(
        actual.confidence_interval(),
        expected.confidence_interval(),
        strict=True,
    ):
        check(result, target)


@pytest.mark.parametrize("equal_var", [False, True])
def test_from_stats(equal_var):
    a, b = [1.0, 2.0, 3.0, 5.0], [5.0, 7.0, 8.0, 12.0, 16.0]
    args = (
        numpy.mean(a),
        numpy.std(a, ddof=1),
        len(a),
        numpy.mean(b),
        numpy.std(b, ddof=1),
        len(b),
    )
    result = stats.ttest_ind_from_stats(*args, equal_var=equal_var)
    expected = reference.ttest_ind(a, b, equal_var=equal_var)
    check(result.statistic, expected.statistic)
    check(result.pvalue, expected.pvalue)
    fit = stats.ttest_ind(a, b, equal_var=equal_var)
    check(fit.confidence_interval().low, expected.confidence_interval().low)


@pytest.mark.parametrize("size", [2, 3, 7, 30, 200, 1000, 1000000])
@pytest.mark.parametrize("t", [0.001, 1, 2, 5, 12, 30])
def test_small_tail(size, t):
    result = stats.ttest_ind_from_stats(
        t, 1, size, 0, 1, size, alternative="greater"
    )
    oracle = reference.ttest_ind_from_stats(
        t, 1, size, 0, 1, size, alternative="greater"
    )
    assert result.pvalue == pytest.approx(oracle.pvalue, rel=1e-10, abs=1e-305)
