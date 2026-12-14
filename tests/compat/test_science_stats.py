"""Check the Piko statistical kernels against the installed SciPy."""

import numpy
import pytest
from piko.science import stats
from scipy import stats as reference

from piko import np


def check(actual, expected):
    if isinstance(actual, np.ndarray):
        assert actual.shape == expected.shape
        assert str(actual.dtype) == str(expected.dtype)
        if not actual.size:
            return
        actual = actual.tolist()
    numpy.testing.assert_allclose(
        actual,
        expected,
        rtol=2e-6 if expected.dtype == "float32" else 1e-13,
        atol=1e-14,
    )


@pytest.mark.parametrize("axis", [None, 0, 1, -1])
@pytest.mark.parametrize("policy", ["propagate", "omit"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    "name, options",
    [
        *(
            ("rankdata", {"method": method})
            for method in ("average", "ordinal", "dense", "min", "max")
        ),
        ("zscore", {"ddof": 1}),
        ("sem", {"keepdims": True}),
        ("median_abs_deviation", {"scale": "normal"}),
    ],
)
def test_statistics(name, options, dtype, policy, axis):
    data = (
        numpy.random.default_rng(42).integers(-4, 5, (6, 7, 8)).astype(dtype)
    )
    data[2, 1, 1] = numpy.nan
    args = dict(options, axis=axis, nan_policy=policy)
    a = np.array(data.tolist(), dtype=dtype)
    result = getattr(stats, name)(a[::-1, 1::2, :].T, **args)
    expected = getattr(reference, name)(data[::-1, 1::2, :].T, **args)
    check(result, expected)


@pytest.mark.parametrize(
    "name", ["rankdata", "zscore", "sem", "median_abs_deviation"]
)
def test_invalid_policy(name):
    f = getattr(stats, name)
    with pytest.raises(ValueError):
        f([1, np.nan], nan_policy="raise")
    with pytest.raises(ValueError):
        f([1, 2], nan_policy="ignore")
    with pytest.raises(TypeError):
        f([1j, 2j])


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize(
    "name", ["rankdata", "zscore", "sem", "median_abs_deviation"]
)
@pytest.mark.parametrize("axis", [None, 0, 1])
def test_empty_and_constant(name, axis):
    for data in (
        numpy.empty((0, 3)),
        numpy.ones((2, 3)),
        numpy.full((3, 4), numpy.nan),
    ):
        actual = getattr(stats, name)(np.asarray(data), axis=axis)
        expected = getattr(reference, name)(data, axis=axis)
        check(actual, expected)


@pytest.mark.parametrize("n", [2, 3, 4, 10, 100, 201, 202, 1000, 10000])
@pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
def test_correlation(n, alternative):
    x, y = numpy.random.default_rng(42).standard_normal((2, n))
    for f in ("pearsonr", "linregress"):
        actual = getattr(stats, f)(
            x.tolist(), y.tolist(), alternative=alternative
        )
        expected = getattr(reference, f)(x, y, alternative=alternative)
        numpy.testing.assert_allclose(actual, expected, rtol=1e-10, atol=2e-14)
        if f == "pearsonr":
            numpy.testing.assert_allclose(
                actual.confidence_interval(),
                expected.confidence_interval(),
                atol=2e-14,
            )
        else:
            assert actual.intercept_stderr == pytest.approx(
                expected.intercept_stderr, nan_ok=True
            )


@pytest.mark.parametrize("axis", [None, 0, 1, -1])
@pytest.mark.parametrize("f", ["pearsonr", "linregress"])
def test_correlation_axes(axis, f):
    x, y = numpy.random.default_rng(135).normal(size=(2, 7, 9, 13))
    y += 0.8 * x
    actual = getattr(stats, f)(x.tolist(), y.tolist(), axis=axis)
    expected = getattr(reference, f)(x, y, axis=axis)
    for result, target in zip(actual, expected, strict=True):
        check(result, target)


@pytest.mark.parametrize("factor", [1e-200, 1e200])
def test_extreme_pearson(factor):
    x, y = numpy.random.default_rng(42).normal(size=(2, 64)) * factor
    numpy.testing.assert_allclose(
        stats.pearsonr(x, y), reference.pearsonr(x, y), rtol=1e-12
    )


@pytest.mark.parametrize("alternative", ["less", "greater", "two-sided"])
@pytest.mark.parametrize("policy", ["propagate", "omit"])
def test_spearman(alternative, policy):
    data = numpy.random.default_rng(42).integers(-4, 5, (2, 100)).astype(float)
    for i in range(2):
        data[i, 4 * i] = numpy.nan
        for axis, values in ((0, data.T), (1, data)):
            kwargs = {
                "axis": axis,
                "nan_policy": policy,
                "alternative": alternative,
            }
            actual = stats.spearmanr(values.tolist(), **kwargs)
            expected = reference.spearmanr(values, **kwargs)
            numpy.testing.assert_allclose(actual, expected, rtol=1e-12)


def test_regression_perfect_line():
    fit = stats.linregress([1, 2, 3], [2, 4, 6])
    assert fit.slope == 2
    assert fit.intercept == fit.stderr == fit.intercept_stderr == 0
    assert fit.pvalue == pytest.approx(
        reference.linregress([1, 2, 3], [2, 4, 6]).pvalue, abs=1e-22
    )


@pytest.mark.parametrize("policy", ["propagate", "omit", "raise"])
def test_spearman_matrix(policy):
    data = numpy.random.default_rng(42).integers(-4, 5, (50, 7)).astype(float)
    if policy != "raise":
        data[1, 2] = numpy.nan
        data[8, 3] = numpy.nan
    actual = stats.spearmanr(data[:, :3], data[:, 3:], nan_policy=policy)
    expected = reference.spearmanr(data, nan_policy=policy)
    check(actual.statistic, expected.statistic)
    check(actual.pvalue, expected.pvalue)


@pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
def test_broadcasting(alternative):
    rng = numpy.random.default_rng(42)
    x = rng.normal(size=(2, 1, 13))
    y = rng.normal(size=(5, 13))
    actual = stats.pearsonr(x, y, axis=-1, alternative=alternative)
    expected = reference.pearsonr(x, y, axis=-1, alternative=alternative)
    check(actual.statistic, expected.statistic)
    check(actual.pvalue, expected.pvalue)
    for result, target in zip(
        actual.confidence_interval(),
        expected.confidence_interval(),
        strict=True,
    ):
        check(result, target)
    x[1, 0, 4] = numpy.nan
    y[0, 6] = numpy.nan
    fit = stats.linregress(
        x,
        y,
        axis=-1,
        alternative=alternative,
        nan_policy="omit",
        keepdims=True,
    )
    oracle = reference.linregress(
        x,
        y,
        axis=-1,
        alternative=alternative,
        nan_policy="omit",
        keepdims=True,
    )
    for result, target in zip(fit, oracle, strict=True):
        check(result, target)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_precision_loss():
    data = [0.1] * 3
    check(stats.zscore(data), reference.zscore(data))
    assert stats.spearmanr([1, 2, 3], [2, 4, 6]).pvalue == 0
    assert stats.sem([1.0, 2.0, 3.0], ddof=3) == numpy.inf
    for func in ("sem", "median_abs_deviation"):
        check(
            getattr(stats, func)(3.0, keepdims=True),
            getattr(reference, func)(3.0, keepdims=True),
        )


@pytest.mark.parametrize("axis", [None, 0, 1, -1])
@pytest.mark.parametrize("policy", ["propagate", "omit"])
@pytest.mark.parametrize(
    "name,kwargs",
    [
        ("iqr", {"scale": "normal", "rng": (10, 95)}),
        ("iqr", {"interpolation": "nearest"}),
        ("iqr", {"interpolation": "midpoint"}),
        ("kurtosis", {"bias": False, "fisher": False}),
        ("kurtosis", {}),
        ("moment", {"order": 3}),
        ("moment", {"order": 2, "center": 1.5}),
        ("skew", {"bias": False}),
        ("skew", {}),
        ("trim_mean", {"proportiontocut": 0.2}),
        ("variation", {"ddof": 1}),
    ],
)
def test_descriptive(name, kwargs, axis, policy):
    data = numpy.random.default_rng(42).standard_normal((12, 8, 7)) + 1.5
    data[2, 1, 1] = numpy.nan
    args = dict(kwargs, axis=axis, nan_policy=policy, keepdims=True)
    actual = getattr(stats, name)(np.asarray(data), **args)
    expected = getattr(reference, name)(data, **args)
    numpy.testing.assert_allclose(
        actual.tolist(), expected, rtol=3e-13, atol=3e-14
    )
    assert actual.shape == expected.shape


@pytest.mark.parametrize("kind", ["rank", "strict", "weak", "mean"])
@pytest.mark.parametrize("policy", ["propagate", "omit"])
def test_percentiles(kind, policy):
    data = [1, 1, 2, 2, 2, 3, numpy.nan, 4]
    for scores in (2, [[1, 2.1, numpy.nan], [-numpy.inf, 0, numpy.inf]]):
        result = stats.percentileofscore(data, scores, kind, policy)
        check(result, reference.percentileofscore(data, scores, kind, policy))


def test_reject_masks_before_unpacking():
    for data in (
        numpy.ma.array([1.0, 2.0, 3.0], mask=[False, True, False]),
        np.ma.masked_invalid([1.0, np.nan, 3.0]),
    ):
        with pytest.raises(TypeError, match="Masked"):
            stats.zscore(data)
