"""Parametric group comparisons and variance tests."""

import warnings

import numpy
import pytest
from piko.science import stats
from scipy import stats as reference

METHODS = [
    ("f_oneway", {}),
    ("f_oneway", {"equal_var": False}),
    ("bartlett", {}),
    ("levene", {}),
    ("levene", {"center": "mean"}),
    ("levene", {"center": "trimmed", "proportiontocut": 0.2}),
]


@pytest.mark.parametrize(("name", "options"), METHODS)
@pytest.mark.parametrize("policy", ["propagate", "omit", "raise"])
@pytest.mark.parametrize("axis", [1, None])
def test_comparison(name, options, policy, axis):
    rng = numpy.random.default_rng(42)
    rows = [
        rng.normal(i / 8, 1 + i / 3, size=(2, n, 3))
        for i, n in enumerate((5, 11, 17, 45))
    ]
    if policy != "raise":
        rows[1][1, 0, 1] = numpy.nan
    args = dict(nan_policy=policy, axis=axis, keepdims=True, **options)
    actual = getattr(stats, name)(*rows, **args)
    expected = getattr(reference, name)(*rows, **args)
    for result, target in zip(actual, expected, strict=True):
        assert result.shape == target.shape
        numpy.testing.assert_allclose(
            result.tolist(), target, rtol=5e-11, atol=2e-13
        )


@pytest.mark.parametrize(("name", "options"), METHODS)
def test_degenerate(name, options):
    for groups in [
        ([1.0], [2.0]),
        ([1.0], [2.0, 3.0]),
        ([1.0, 1.0], [2.0, 2.0]),
        ([1.0, 1.0], [1.0, 1.0]),
        ([1.0, 1.0], [2.0, 3.0]),
        ([1.0, 2.0], [4.0, 7.0]),
        ([], [1.0]),
    ]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            expected = getattr(reference, name)(*groups, **options)
        actual = getattr(stats, name)(*groups, **options)
        numpy.testing.assert_allclose(actual, expected, atol=1e-14)


@pytest.mark.parametrize("equal_var", [False, True])
def test_equivalence_to_ttest(equal_var):
    x, y = [1.0, 3.0, 5.0, 4.0], [3.0, 5.0, 2.0, 9.0, 8.0]
    t = stats.ttest_ind(x, y, equal_var=equal_var)
    for scale, offset in ((1.0, 2**48), (1e-200, 0.0), (1e200, 0.0)):
        f = stats.f_oneway(
            [v * scale + offset for v in x],
            [v * scale + offset for v in y],
            equal_var=equal_var,
        )
        assert f.statistic == pytest.approx(t.statistic**2, rel=1e-12)
        assert f.pvalue == pytest.approx(t.pvalue, rel=1e-12)


def test_errors():
    with pytest.raises(ValueError):
        stats.levene([1, 2], [3, 4], center="other")
    with pytest.raises(ValueError):
        stats.levene([1, 2], [3, 4], center="trimmed", proportiontocut=0.8)
    with pytest.raises(TypeError):
        stats.f_oneway([1, 2], [3, 4], equal_var="False")
