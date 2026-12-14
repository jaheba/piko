"""Weighted statistics, missing observations and probability normalization."""

import warnings

import numpy
import pytest
from piko.science import stats
from scipy import stats as reference

from piko import np


def check(actual, expected):
    if isinstance(expected, numpy.ndarray):
        assert isinstance(actual, np.ndarray)
        assert actual.shape == expected.shape
        actual = actual.tolist()
    numpy.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize("axis", [0, 1, -1, None])
@pytest.mark.parametrize("name", ["gmean", "hmean", "pmean", "entropy"])
@pytest.mark.parametrize("policy", ["omit", "propagate", "raise"])
def test_weighted(name, axis, policy):
    x = numpy.arange(1.0, 25.0).reshape(2, 3, 4)
    w = numpy.arange(2.0, 26.0).reshape(x.shape)
    if policy != "raise":
        x[0, 0, 1] = numpy.nan
        w[1, 2, 2] = numpy.nan
    args = {"axis": axis, "nan_policy": policy, "keepdims": True}
    if name == "pmean":
        args["p"] = 2.5
    if name == "entropy":
        args["base"] = 2.0
    for weights in (None, w, w[:1] if axis is not None else w.ravel()):
        args["qk" if name == "entropy" else "weights"] = weights
        actual = getattr(stats, name)(x, **args)
        expected = getattr(reference, name)(x, **args)
        check(actual, expected)


@pytest.mark.parametrize("p", [-3, -1, 0, 0.5, 1, 2, 3])
def test_power_means(p):
    for x in (
        [0.0, 1.0, 2.0],
        [1, 2, 3],
        [1, 1, 1],
        [0.0, 0.0, 0.0],
        [-1.0, 2.0, 3.0],
        [1, numpy.inf, 3.0],
    ):
        for w in ([1.0, 2.0, 3.0], [0.0, 1.0, 2.0], [0.0, 0.0, 0.0], None):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                expected = reference.pmean(x, p, weights=w)
            check(stats.pmean(x, p, weights=w), expected)


@pytest.mark.parametrize(
    "p,q",
    [
        ([], None),
        ([1, 0], [0, 1]),
        ([2, 4, 0], [2, 4, 0]),
        ([0, 0], None),
        ([1, -1], None),
        ([1, 2], None),
        ([numpy.nan], None),
    ],
)
def test_entropy(p, q):
    for base in (1, 2, None, 0.5):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            expected = reference.entropy(p, q, base=base, nan_policy="omit")
        check(stats.entropy(p, q, base=base, nan_policy="omit"), expected)


def test_weighted_errors():
    for f in (stats.hmean, stats.gmean):
        with pytest.raises(ValueError):
            f([1.0, numpy.nan], nan_policy="raise")
        with pytest.raises(ValueError):
            f([1.0, 2.0], weights=[1.0, numpy.nan], nan_policy="raise")
        with pytest.raises(ValueError):
            f([1.0, 2.0], weights=[1.0, 2.0, 3.0])
        with pytest.raises(NotImplementedError):
            f([1.0, 2.0], dtype="int64")
    with pytest.raises(ValueError):
        stats.entropy([1.0, 2.0], base=0)


@pytest.mark.parametrize("axis", [0, 1, -1, None])
@pytest.mark.parametrize("policy", ["omit", "propagate"])
def test_reference_standardization(axis, policy):
    x = numpy.arange(1.0, 13.0).reshape(3, 4)
    ref = x.copy()
    ref[1, 2] = numpy.nan
    args = {"axis": axis, "nan_policy": policy}
    check(stats.gzscore(ref, **args), reference.gzscore(ref, **args))
    for other in (ref, ref[:2] if axis == 0 else ref[:, :3]):
        check(stats.zmap(x, other, **args), reference.zmap(x, other, **args))


def test_zero_reference_variance():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        check(stats.zmap([0, 1, 2], [1, 1]), reference.zmap([0, 1, 2], [1, 1]))


def test_power_mean_range():
    assert stats.pmean([1e308, 1e308], 1) == pytest.approx(1e308)
    assert stats.entropy([1e308, 1e308], base=2) == pytest.approx(1.0)
    for p in (1e-14, -1e-14):
        assert stats.pmean([1.0, 2.0, 3.0], p) == pytest.approx(
            6 ** (1 / 3), rel=1e-13
        )
        # With reciprocal inputs log(M_p) = log(cosh(p*log(x)))/p.
        # The next term is below machine precision at this scale.
        expected = 1 + 0.5 * p * numpy.log(1e300) ** 2
        assert stats.pmean([1e300, 1e-300], p) == pytest.approx(
            expected, rel=1e-12
        )
