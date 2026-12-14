"""Normality tests against SciPy, including exact symmetry."""

import warnings

import numpy as np
import pytest
from piko.science import stats
from scipy import stats as ref


@pytest.mark.parametrize(
    "name", ["skewtest", "kurtosistest", "normaltest", "jarque_bera"]
)
@pytest.mark.parametrize("axis", [None, 0, 1, -1, (0, 1)])
@pytest.mark.parametrize("policy", ["propagate", "omit"])
@pytest.mark.parametrize("keep", [False, True])
def test_normality(name, axis, policy, keep):
    rng = np.random.default_rng(42)
    data = rng.gamma(2.5, size=(10, 11, 12))
    data[2, 3, 4] = np.nan
    choices = (
        ["less", "greater", "two-sided"]
        if name in ("skewtest", "kurtosistest")
        else [None]
    )
    for alternative in choices:
        kw = {"axis": axis, "keepdims": keep, "nan_policy": policy}
        if alternative:
            kw["alternative"] = alternative
        a = getattr(stats, name)(data.tolist(), **kw)
        b = getattr(ref, name)(data, **kw)
        for actual, expected in zip(a, b, strict=True):
            np.testing.assert_allclose(
                actual.tolist() if hasattr(actual, "tolist") else actual,
                expected,
                rtol=2.0e-11,
                atol=2.0e-13,
                equal_nan=True,
            )


@pytest.mark.parametrize(
    "name", ["skewtest", "kurtosistest", "normaltest", "jarque_bera"]
)
def test_symmetry_and_degenerate_samples(name):
    for x in [list(range(20)), [1] * 20, [1], [1, 2, 3], list(range(5))]:
        a = getattr(stats, name)(x)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            b = getattr(ref, name)(x)
        np.testing.assert_allclose(a, b, atol=1.0e-12, equal_nan=True)
    with pytest.raises(ValueError):
        getattr(stats, name)([1, np.nan, 3], nan_policy="raise")


def test_outlier_tail():
    x = [0.0] * 200 + [1.0]
    for f in [stats.skewtest, stats.kurtosistest]:
        result = f(x, alternative="greater")
        assert result.statistic > 1 and 0 < result.pvalue < 1.0e-8
        assert f(x, alternative="less").pvalue == pytest.approx(
            1.0 - result.pvalue
        )
