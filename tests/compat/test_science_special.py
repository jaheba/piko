"""Check real special functions, broadcasting and exponential reductions."""

import numpy
import pytest
from piko.science import special
from scipy import special as reference

from piko import np


def check(actual, expected, rtol=3e-13, atol=1e-305):
    if isinstance(actual, np.ndarray):
        assert actual.shape == expected.shape
        actual = actual.tolist()
    numpy.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize(
    "name",
    [
        "expit",
        "log_expit",
        "logit",
        "erf",
        "erfc",
        "erfinv",
        "erfcinv",
        "ndtri_exp",
        "erfcx",
        "ndtr",
        "log_ndtr",
        "ndtri",
        "gamma",
        "gammaln",
        "gammasgn",
        "entr",
    ],
)
def test_unary(name):
    x = numpy.array(
        [
            -numpy.inf,
            -1000,
            -100,
            -10,
            -3.5,
            -1,
            -0.5,
            -1e-20,
            -0.0,
            0.0,
            1e-200,
            1e-20,
            0.01,
            0.49999999999,
            0.5,
            0.99999,
            1.0,
            1.5,
            2.0,
            5.0,
            12,
            38,
            100,
            1000,
            numpy.inf,
            numpy.nan,
        ]
    )
    func = getattr(special, name)
    oracle = getattr(reference, name)
    # lgamma is near zero at x=1. Use an absolute error in this region.
    atol = 1e-15 if name == "gammaln" else 1e-305
    check(func(x.tolist()), oracle(x), atol=atol)
    check(func(0.5), oracle(0.5))
    a = np.asarray(x)
    out = a[::-1]
    assert func(a, out=out) is out
    check(out, oracle(x), atol=atol)


@pytest.mark.parametrize(
    "name", ["xlogy", "xlog1py", "rel_entr", "kl_div", "stdtr", "stdtrit"]
)
def test_binary(name):
    x = numpy.array([0, 0.5, 1, 2.4, 11, 100])[:, None]
    y = numpy.array([-2, -1, -0.2, 0.0, 0.01, 0.5, 0.98, 2.0, numpy.nan])
    if name == "stdtrit":
        y = numpy.array([0.001, 0.025, 0.5, 0.9999])
    oracle = getattr(reference, name)
    check(
        getattr(special, name)(x.tolist(), y.tolist()),
        oracle(x, y),
        rtol=3e-10,
    )


@pytest.mark.parametrize(
    "axis", [None, 0, 1, -1, (), (0, 2), (-1, 0), (0, 1, 2)]
)
@pytest.mark.parametrize("name", ["softmax", "log_softmax", "logsumexp"])
def test_normalization(axis, name):
    x = numpy.random.default_rng(42).standard_normal((3, 4, 5)) * 40 + 1000
    check(
        getattr(special, name)(x.tolist(), axis=axis),
        getattr(reference, name)(x, axis=axis),
        rtol=1e-10,
        atol=5e-16 if name == "log_softmax" else 1e-305,
    )


@pytest.mark.parametrize("axis", [None, 0, -1])
def test_logsumexp_sign(axis):
    x = numpy.array(
        [[1.0, 2.0, 3.0], [1000, 1000, 1000], [numpy.inf, -numpy.inf, 0.0]]
    )
    weights = numpy.array([0.0, -1.0, 1.0])
    actual = special.logsumexp(
        x, axis, b=weights, return_sign=True, keepdims=True
    )
    expected = reference.logsumexp(
        x, axis, b=weights, return_sign=True, keepdims=True
    )
    for result, target in zip(actual, expected, strict=True):
        check(result, target)


@pytest.mark.parametrize("weights", [[1, 1], [-1, -1], [1, -1]])
def test_logsumexp_small_corrections(weights):
    x = [0.0, -50.0]
    assert special.logsumexp(x, b=weights, return_sign=True) == pytest.approx(
        reference.logsumexp(x, b=weights, return_sign=True), abs=0, rel=1e-14
    )


@pytest.mark.parametrize("keepdims", [True, False])
def test_logsumexp_broadcast_rows(keepdims):
    x = numpy.arange(12.0).reshape(4, 1, 3)
    weights = numpy.array([[-0.01], [0.2], [1.5]])
    actual = special.logsumexp(
        np.array(x)[:, :, ::-1], (-1, 0), weights, keepdims, True
    )
    expected = reference.logsumexp(
        x[:, :, ::-1], (-1, 0), weights, keepdims, True
    )
    for result, target in zip(actual, expected, strict=True):
        check(result, target)


def test_logsumexp_duplicate_axes():
    with pytest.raises(ValueError):
        special.logsumexp([[1, 2]], (0, -2))


def test_scaled_normal_tails():
    x = numpy.array(
        [
            -1e300,
            -1e20,
            -1e8,
            -2000.0,
            -701.0,
            -1e-180,
            -1e-200,
            -1e-251,
            -1e-310,
        ]
    )
    check(special.ndtri_exp(x), reference.ndtri_exp(x))
    check(special.log_ndtr(special.ndtri_exp(x)), x)
    x = numpy.array([-27.0, -26.6, 9.99, 10.0, 50.0, 1e100])
    check(special.erfcx(x), reference.erfcx(x))


def test_logsumexp_boundaries():
    for x in (
        [0.0, -50.0],
        [-numpy.inf, -numpy.inf],
        [numpy.inf, 1000.0],
        [numpy.nan, 1000.0],
        [],
    ):
        actual = special.logsumexp(x, return_sign=True)
        expected = reference.logsumexp(x, return_sign=True)
        for v, w in zip(actual, expected, strict=True):
            check(v, w)


@pytest.mark.parametrize("name", ["gammainc", "gammaincc"])
def test_gamma_extreme_shapes(name):
    for a in (1e-14, 1e-8, 1e-3, 1e6, 1e9, 1e14):
        x = (
            numpy.array([0.01, 0.8, 1, 3])
            if a < 1
            else a + numpy.array([-3, -1, 0, 1, 10]) * numpy.sqrt(a)
        )
        check(
            getattr(special, name)(a, x),
            getattr(reference, name)(a, x),
            rtol=2e-12,
        )


@pytest.mark.parametrize("name", ["gammainc", "gammaincc"])
def test_gamma_tails(name):
    a = numpy.array([0, 1e-4, 0.5, 1, 1.3, 10, 20, 100, 1e4, 1e6])[:, None]
    x = numpy.array([0, 0.01, 0.3, 1, 5, 21, 80, 500, 1e4, 1e6, numpy.inf])
    result = getattr(special, name)(a, x)
    expected = getattr(reference, name)(a, x)
    numpy.testing.assert_allclose(
        result.tolist(), expected, rtol=1e-10, atol=1e-300
    )


@pytest.mark.parametrize("name", ["gammaincinv", "gammainccinv"])
def test_inverse_gamma(name):
    a = numpy.array([0.001, 0.1, 0.5, 1, 4, 22.5, 200, 1e4, numpy.inf])[
        :, None
    ]
    p = numpy.array([0, 1e-250, 1e-16, 0.01, 0.2, 0.5, 0.95, 1 - 1e-14, 1])
    out = np.empty((len(a), len(p)))
    assert getattr(special, name)(a, p, out=out) is out
    check(out, getattr(reference, name)(a, p), rtol=2e-11, atol=1e-305)


@pytest.mark.parametrize("name", ["betaincinv", "betainccinv"])
def test_inverse_beta(name):
    a = numpy.array([0.01, 0.5, 1, 1, 2.1, 15, 1000, 1e4, 0, -1])[:, None]
    b = numpy.array([1e4, 0.5, 1, 0.2, 1, 1000, 15, 0.01, 1, 2])[:, None]
    p = numpy.array(
        [0.0, 1e-100, 1e-8, 0.01, 0.25, 0.49, 0.5, 0.51, 0.9, 1 - 1e-12, 1]
    )
    out = np.empty((len(a), len(p)))
    assert getattr(special, name)(a, b, p, out=out) is out
    check(out, getattr(reference, name)(a, b, p), rtol=3e-10, atol=1e-300)


@pytest.mark.parametrize("name", ["betainc", "betaincc"])
def test_beta_tails(name):
    a = numpy.array([0, 0.5, 1, 1.3, 10, 20, 50, 100, 1e4, 1e6])[:, None]
    b = numpy.array([2, 4, 0.5, 0.3, 20, 30, 1, 120, 1e4, 1e6])[:, None]
    x = numpy.array([0, 0.001, 0.1, 0.25, 0.45, 0.5, 0.500005, 0.8, 0.999, 1])
    result = getattr(special, name)(a, b, x)
    expected = getattr(reference, name)(a, b, x)
    numpy.testing.assert_allclose(
        result.tolist(), expected, rtol=2e-10, atol=1e-280
    )
    check(special.betaln(a, b), reference.betaln(a, b), rtol=1e-10)
