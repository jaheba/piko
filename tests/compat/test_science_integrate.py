"""Check numerical quadrature against SciPy."""

import math

import numpy
import pytest
from piko.science import integrate
from scipy import integrate as reference

from piko import np


def check(actual, expected):
    if isinstance(actual, np.ndarray):
        assert actual.shape == expected.shape
        if not actual.size:
            return
        actual = actual.tolist()
    numpy.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize(
    "name",
    ["trapezoid", "cumulative_trapezoid", "simpson", "cumulative_simpson"],
)
@pytest.mark.parametrize("n", [1, 2, 3, 6, 9, 20])
@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("spacing", ["uniform", "vector", "matrix"])
def test_tabulated(name, n, axis, spacing):
    rng = numpy.random.default_rng(42)
    shape = [3, 4, 5]
    shape[axis] = n
    data = rng.normal(size=shape)
    if spacing == "uniform":
        options = {"dx": 0.3}
    elif spacing == "vector":
        options = {"x": numpy.cumsum(rng.uniform(0.1, 1, n))}
    else:
        options = {"x": numpy.cumsum(rng.uniform(0.1, 1, shape), axis=axis)}
    if name.startswith("cumulative") and n % 2 == 0:
        options["initial"] = 2.0 if name == "cumulative_simpson" else 0
    check(
        getattr(integrate, name)(np.asarray(data), axis=axis, **options),
        getattr(reference, name)(data, axis=axis, **options),
    )


@pytest.mark.parametrize("power", range(1, 9))
def test_romb(power):
    data = numpy.random.default_rng(42).standard_normal((2, 2**power + 1))
    check(integrate.romb(data, dx=0.1), reference.romb(data, dx=0.1))


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 12, 16, 32, 64])
def test_gaussian(n):
    def f(x, k):
        return [x * k, x**2, x**8]

    def oracle(x, k):
        return numpy.asarray(f(x, k))

    actual, err = integrate.fixed_quad(f, -1, 2, args=(3,), n=n)
    expected, _ = reference.fixed_quad(oracle, -1, 2, args=(3,), n=n)
    check(actual, expected)
    assert err is None


def test_reversed_and_invalid():
    assert integrate.trapezoid([1, 2, 3], [2, 1, 0]) == -4
    with pytest.raises(ValueError):
        integrate.cumulative_simpson([1, 2, 3], x=[1, 3, 2])
    with pytest.raises(ValueError):
        integrate.romb([1, 2, 3, 4])
    with pytest.raises(ValueError):
        integrate.cumulative_trapezoid([1, 2], initial=1)


@pytest.mark.parametrize(
    "func,a,b,kwargs",
    [
        (math.sin, 0, math.pi, {}),
        (lambda x: math.exp(-x * x), -math.inf, math.inf, {}),
        (lambda x: math.exp(-x), 0, math.inf, {}),
        (math.exp, -math.inf, 0, {}),
        (lambda x: 1 / math.sqrt(x), 0, 1, {"limit": 100}),
        (lambda x: math.sin(200 * x), 0, 1, {}),
        (lambda x, k: x**k, 3, 1, {"args": (3,)}),
        (lambda x: float(x > 0.3), -2, 1, {"points": [0.3, 0.3, 7]}),
    ],
)
def test_quad(func, a, b, kwargs):
    estimate, error = integrate.quad(func, a, b, **kwargs)
    expected, _ = reference.quad(func, a, b, **kwargs)
    assert abs(estimate - expected) <= max(error, 1e-13)
    assert 0 <= error <= 1.49e-8 * max(1, abs(estimate))


def test_quad_limits():
    with pytest.warns(integrate.IntegrationWarning):
        integrate.quad(math.log, 0, 1, limit=1)
    with pytest.raises(ValueError):
        integrate.quad(math.sin, 0, 1, epsabs=0, epsrel=0)
    with pytest.raises(ValueError):
        integrate.quad(math.sin, 0, math.inf, points=[1])
    with pytest.raises(NotImplementedError):
        integrate.quad(math.sin, 0, 1, weight="sin")
