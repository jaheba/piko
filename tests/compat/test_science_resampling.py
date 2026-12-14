"""Exact permutation distributions and intervals from shared bootstrap draws."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
from piko.science import stats
from scipy import stats as ref

from piko import np as pnp


def difference(x, y, axis=-1):
    return x.mean(axis=axis) - y.mean(axis=axis)


def check(actual, expected):
    if isinstance(actual, pnp.ndarray):
        actual = actual.tolist()
    np.testing.assert_allclose(actual, expected, rtol=3e-12, atol=2e-13)


@pytest.mark.parametrize("kind", ["independent", "pairings", "samples"])
@pytest.mark.parametrize("alternative", ["less", "greater", "two-sided"])
@pytest.mark.parametrize("batch", [None, 1, 7])
def test_exact(kind, alternative, batch):
    data = ([[1.0, 4, 5], [2.0, -3, 7]], [6.0, 3, -2])
    kwargs = {
        "permutation_type": kind,
        "alternative": alternative,
        "batch": batch,
        "axis": -1,
        "n_resamples": math.inf,
    }
    result = stats.permutation_test(data, difference, **kwargs)
    expected = ref.permutation_test(data, difference, **kwargs)
    check(result.statistic, expected.statistic)
    check(result.pvalue, expected.pvalue)
    check(result.null_distribution, expected.null_distribution)


@pytest.mark.parametrize("number", [5, math.inf])
@pytest.mark.parametrize("alternative", ["less", "greater", "two-sided"])
def test_undefined_observed_statistic(number, alternative):
    data = ([[1.0, math.nan, 2.0], [1.0, 2.0, 3.0]], [4.0, 5.0, 6.0])
    options = {
        "axis": -1,
        "n_resamples": number,
        "alternative": alternative,
        "rng": 42,
    }
    result = stats.permutation_test(data, difference, **options)
    expected = ref.permutation_test(data, difference, **options)
    check(result.statistic, expected.statistic)
    assert math.isnan(result.pvalue[0]) and math.isnan(expected.pvalue[0])
    assert math.isfinite(result.pvalue[1])
    assert result.null_distribution.shape == expected.null_distribution.shape
    if number == math.inf:
        check(result.pvalue, expected.pvalue)


@pytest.mark.parametrize("kind", ["samples", "pairings"])
def test_single_permutation(kind):
    data = ([2, 4, 3],)

    def weighted(x):
        return 2 * x[0] + x[2]

    kwargs = {"permutation_type": kind, "batch": 3}
    result = stats.permutation_test(data, weighted, **kwargs)
    expected = ref.permutation_test(data, weighted, **kwargs)
    check(result.null_distribution, expected.null_distribution)
    check(result.pvalue, expected.pvalue)


@pytest.mark.parametrize("kind", ["independent", "samples"])
def test_three_samples(kind):
    data = ([1, 4], [2, 3], [0, -2])

    def statistic(x, y, z):
        return x.sum() - 2 * y.sum() + z.sum()

    result = stats.permutation_test(data, statistic, permutation_type=kind)
    expected = ref.permutation_test(data, statistic, permutation_type=kind)
    check(result.null_distribution, expected.null_distribution)
    check(result.pvalue, expected.pvalue)


@pytest.mark.parametrize("kind", ["independent", "pairings", "samples"])
def test_random_permutations(kind):
    x = pnp.arange(12)
    y = x + 1

    def statistic(x, y, axis=-1):
        return (x * y).mean(axis=axis)

    kw = {
        "permutation_type": kind,
        "n_resamples": 71,
        "alternative": "greater",
    }
    a = stats.permutation_test((x, y), statistic, rng=42, **kw)
    b = stats.permutation_test(
        (x, y), statistic, batch=11, random_state=42, **kw
    )
    check(a.null_distribution, b.null_distribution.tolist())
    assert a.null_distribution.shape == (71,)
    observed = statistic(x, y)
    assert (
        a.pvalue
        == (1 + sum(v >= observed for v in a.null_distribution.tolist())) / 72
    )


@pytest.mark.parametrize("alternative", ["less", "greater", "two-sided"])
@pytest.mark.parametrize("method", ["percentile", "basic", "BCa"])
@pytest.mark.parametrize("paired", [False, True])
def test_bootstrap_from_same_distribution(alternative, method, paired):
    x = np.array([[1.0, -2, 3.5, 4, 6, 9], [3.0, 5, 7, 10, -10, -20]]).T
    y = np.array([1.0, 2.0, 3.0, 1.0, 1.0, 5.0])[:, None]
    if not paired:
        y = y[:4]
    data = x.tolist(), y.tolist()
    kwargs = {
        "alternative": alternative,
        "method": method,
        "paired": paired,
        "batch": 11,
    }
    result = stats.bootstrap(
        data, difference, n_resamples=199, rng=123, **kwargs
    )
    previous = SimpleNamespace(
        bootstrap_distribution=np.array(result.bootstrap_distribution.tolist())
    )
    expected = ref.bootstrap(
        (x, y), difference, n_resamples=0, bootstrap_result=previous, **kwargs
    )
    assert result.bootstrap_distribution.shape == (2, 199)
    check(result.standard_error, expected.standard_error)
    check(result.confidence_interval.low, expected.confidence_interval.low)
    check(result.confidence_interval.high, expected.confidence_interval.high)


@pytest.mark.parametrize("method", ["BCa", "basic", "percentile"])
def test_scalar_and_extend(method):
    data = ([1.0, 2.0, 9.0, 3.0, 11.0, 4.0],)
    stream = pnp.random.default_rng(45)
    res = stats.bootstrap(data, pnp.mean, n_resamples=200, rng=stream)
    extra = stats.bootstrap(
        data,
        pnp.mean,
        n_resamples=101,
        batch=8,
        rng=stream,
        bootstrap_result=res,
        method=method,
    )
    full = stats.bootstrap(
        data, pnp.mean, n_resamples=301, rng=45, method=method
    )
    assert (
        extra.bootstrap_distribution.tolist()
        == full.bootstrap_distribution.tolist()
    )
    assert res.bootstrap_distribution.shape == (200,)
    previous = SimpleNamespace(
        bootstrap_distribution=np.array(full.bootstrap_distribution.tolist())
    )
    expected = ref.bootstrap(
        data, np.mean, n_resamples=0, bootstrap_result=previous, method=method
    )
    check(extra.confidence_interval, expected.confidence_interval)
    check(extra.standard_error, expected.standard_error)
    recalculated = stats.bootstrap(
        data, pnp.mean, n_resamples=0, bootstrap_result=extra, method=method
    )
    check(recalculated.confidence_interval, expected.confidence_interval)


def test_paired_resampling_preserves_alignment():
    x = pnp.arange(1, 11)

    def slope(a, b):
        return (b / a).mean()

    result = stats.bootstrap(
        (x, x * 2), slope, paired=True, method="basic", rng=42, n_resamples=100
    )
    assert result.bootstrap_distribution.tolist() == [2.0] * 100
    assert result.standard_error == 0
    with pytest.warns(stats.DegenerateDataWarning):
        same = stats.bootstrap(([1, 1, 1],), pnp.mean, n_resamples=50)
    assert math.isnan(same.confidence_interval.high)


@pytest.mark.parametrize("dtype", ["int8", "uint8", "float32", "float64"])
def test_signed_permutation_dtype(dtype):
    x = [1, 2, 3, 5]
    result = stats.permutation_test(
        (pnp.array(x, dtype=dtype),), pnp.mean, permutation_type="samples"
    )
    expected = ref.permutation_test(
        (np.array(x, dtype=dtype),), np.mean, permutation_type="samples"
    )
    check(result.null_distribution, expected.null_distribution)
    with pytest.raises(TypeError):
        stats.permutation_test(
            ([True, False],), pnp.mean, permutation_type="samples"
        )


def test_mean_stream_and_jackknife():
    x = pnp.array([1.25, 2.0, -0.75, 3.5, 0.0, 5.25, 7.0])

    def average(data, axis=-1):
        return data.mean(axis=axis)

    direct = stats.bootstrap((x,), pnp.mean, rng=42, n_resamples=400)
    generic = stats.bootstrap((x,), average, rng=42, n_resamples=400, batch=23)
    assert (
        direct.bootstrap_distribution.tolist()
        == generic.bootstrap_distribution.tolist()
    )
    check(direct.confidence_interval, generic.confidence_interval)


def test_invalid_resampling():
    for method in (stats.permutation_test, stats.bootstrap):
        for args in [(), ([1],), ([1, 2], [1])]:
            with pytest.raises(ValueError):
                method(args, pnp.mean)
        for kwargs in [
            {"batch": 0},
            {"alternative": "a"},
            {"n_resamples": -1},
            {"vectorized": "yes"},
        ]:
            with pytest.raises(ValueError):
                method(([1, 2], [3, 4]), difference, **kwargs)
        with pytest.raises(TypeError):
            method(([1, 2], [3, 4]), difference, rng=1, random_state=2)
    for kwargs in [
        {"paired": True},
        {"method": "t"},
        {"confidence_level": 2},
        {"n_resamples": 0},
    ]:
        with pytest.raises(ValueError):
            stats.bootstrap(([1, 2], [3, 4, 5]), difference, **kwargs)
    with pytest.raises(ValueError):
        stats.permutation_test(([1, 2],), pnp.mean)
    with pytest.raises(ValueError):
        stats.permutation_test(
            ([1, 2], [3, 4, 5]), difference, permutation_type="samples"
        )
    with pytest.raises(ValueError):
        stats.permutation_test(
            ([1, 2], [3, 4]), difference, permutation_type="bad"
        )
