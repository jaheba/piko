"""Kendall and paired signed ranks against SciPy."""

import warnings

import numpy as np
import pytest
from piko.science import stats
from scipy import stats as ref


def _check(actual, expected):
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_allclose(
            a.tolist() if hasattr(a, "tolist") else a,
            b,
            atol=2e-15,
            rtol=3e-13,
        )
    if hasattr(expected, "zstatistic"):
        z = actual.zstatistic
        np.testing.assert_allclose(
            z.tolist() if hasattr(z, "tolist") else z,
            expected.zstatistic,
            rtol=1e-14,
        )


@pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
@pytest.mark.parametrize("method", ["auto", "exact", "asymptotic"])
@pytest.mark.parametrize("variant", ["b", "c"])
def test_kendall(variant, method, alternative):
    rng = np.random.default_rng(42)
    for n in (2, 3, 6, 9, 13, 31, 34, 52):
        if n == 2 and method == "asymptotic":
            # SciPy 1.18.1 divides by zero in the tie adjustment here.
            continue
        x, y = rng.permutation(n).tolist(), rng.permutation(n).tolist()
        kw = {"variant": variant, "method": method, "alternative": alternative}
        actual = stats.kendalltau(x, y, **kw)
        assert actual.correlation == actual.statistic
        _check(actual, ref.kendalltau(x, y, **kw))
        if method != "exact":
            x, y = rng.integers(0, 5, (2, n)).tolist()
            _check(stats.kendalltau(x, y, **kw), ref.kendalltau(x, y, **kw))


@pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
@pytest.mark.parametrize("zero", ["wilcox", "pratt", "zsplit"])
@pytest.mark.parametrize("method", ["auto", "exact", "asymptotic", "approx"])
@pytest.mark.parametrize("correction", [False, True])
def test_wilcoxon(zero, method, alternative, correction):
    kw = {
        "alternative": alternative,
        "zero_method": zero,
        "method": method,
        "correction": correction,
    }
    rng = np.random.default_rng(77)
    samples = [[0, 0, 0], [1, 1, -1, 0], [1, -1, 2, -3, 3, 4, 0]]
    samples.extend(rng.normal(size=n).tolist() for n in [13, 14, 50, 51])
    samples.append(rng.integers(-5, 5, 14).tolist())
    for x in samples:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            _check(stats.wilcoxon(x, **kw), ref.wilcoxon(x, **kw))


@pytest.mark.parametrize("axis", [None, 0, 1, -1])
@pytest.mark.parametrize("policy", ["omit", "propagate"])
@pytest.mark.parametrize("name", ["kendalltau", "wilcoxon"])
def test_axis(name, policy, axis):
    rng = np.random.default_rng(12)
    x, y = rng.normal(size=(2, 7, 9))
    x[1, 3] = y[2, 1] = np.nan
    kw = {"axis": axis, "nan_policy": policy, "keepdims": True}
    _check(
        getattr(stats, name)(x.tolist(), y.tolist(), **kw),
        getattr(ref, name)(x, y, **kw),
    )


def test_long_runs_and_invalid_parameters():
    assert stats.kendalltau(
        [1, 2], [1, 2], method="asymptotic"
    ).pvalue == pytest.approx(0.31731050786291415)
    x = list(range(100000))
    assert stats.kendalltau(x, x) == (1.0, 0.0)
    assert stats.kendalltau(x, x[::-1]) == (-1.0, 0.0)
    assert stats.wilcoxon([0, 0, 0]).pvalue == 1
    with pytest.raises(ValueError):
        stats.kendalltau([1, 1, 2], [0, 2, 1], method="exact")
    with pytest.raises(ValueError):
        stats.kendalltau([1, 2], [2, 1], variant="a")
    with pytest.raises(ValueError):
        stats.wilcoxon([1, 2], zero_method="split")
    for f in (stats.kendalltau, stats.wilcoxon):
        with pytest.raises(ValueError):
            f([1, 2], [2, 3], method="invalid")
        with pytest.raises(ValueError):
            f([1, 2], [2, np.nan], nan_policy="raise")
