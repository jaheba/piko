"""Adaptive and nested quadrature with analytic and SciPy reference values."""

import cmath
import math
import warnings

import pytest
from piko.science import integrate
from scipy import integrate as ref


@pytest.mark.parametrize("p", [-0.99, -0.9, -0.75, -0.5, -0.05, 0.2])
@pytest.mark.parametrize("reverse", [True, False])
def test_endpoint_singularity(p, reverse):
    def f(x):
        if reverse:
            x = 1 - x
        return x**p * (1 + x * (2 - x))

    result, error, info = integrate.quad(f, 0, 1, full_output=True)
    expected = 1 / (p + 1) + 2 / (p + 2) - 1 / (p + 3)
    assert abs(result - expected) < max(error, 1e-12)
    assert error <= 1.49e-8 * max(1, abs(result))
    assert 1 < info["last"] < 35


def test_endpoint_hidden_jump():
    # Smooth intervals outside the jump must not override a measured
    # discontinuity inside the remaining interval.
    x0 = 0.004
    result, error = integrate.quad(lambda x: x**-0.5 if x < x0 else 1.0, 0, 1)
    assert abs(result - (1 - x0 + 2 * math.sqrt(x0))) < error


def test_small_embedded_difference():
    # Cancellation between the constant and linear terms causes a
    # misleadingly small difference between the two embedded rules.
    p = -0.021831950013531665
    c = [
        0.0024701587085471655,
        0.6320213085278181,
        0.2070080711203517,
        0.746355021079842,
        0.10637047707380876,
    ]

    def f(x):
        return x**p * sum(v * x**i for i, v in enumerate(c))

    expected = sum(v / (i + p + 1) for i, v in enumerate(c))
    result, error = integrate.quad(f, 0, 1)
    assert abs(result - expected) <= max(1e-13, error)


@pytest.mark.parametrize(
    "bounds", [(0, 1), (1, 0), (-math.inf, math.inf), (0, math.inf)]
)
def test_full_output(bounds):
    calls = []

    def f(x):
        calls.append(x)
        return math.exp(-x * x)

    result, error, info = integrate.quad(f, *bounds, full_output=1)
    assert info["neval"] == len(calls)
    expected, _ = ref.quad(lambda x: math.exp(-x * x), *bounds)
    assert abs(result - expected) <= error
    last = info["last"]
    assert last >= 1
    assert info["alist"].shape == (50,)
    assert sum(info["rlist"][:last].tolist()) == pytest.approx(abs(result))
    errors = info["elist"][:last].tolist()
    assert [errors[i] for i in info["iord"][:last].tolist()] == sorted(
        errors, reverse=True
    )
    assert sum(errors) == pytest.approx(error)


def test_points_and_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, _, info, message = integrate.quad(
            math.log, 0, 1, points=[0.5, 0.5, 3], limit=3, full_output=True
        )
    assert "subdivisions" in message
    assert info["last"] == 3
    assert info["pts"].tolist() == [0, 0.5, 1]
    assert sorted(info["level"].tolist()) == [0, 1, 1]
    assert info["ndin"].shape == (3,)


def test_complex():
    def f(x, freq):
        return cmath.exp(1j * freq * x)

    opts = {"complex_func": True, "args": (7,), "points": [0.1]}
    val, err, info = integrate.quad(f, 0, 2, full_output=True, **opts)
    expected, _ = ref.quad(f, 0, 2, **opts)
    assert abs(val - expected) <= max(abs(err), 1e-14)
    assert set(info) == {"real", "imag"}
    assert info["real"][0]["neval"] >= 42
    assert integrate.quad(f, 0, 2, **opts) == (val, err)
    _, _, info = integrate.quad(
        lambda x: complex(math.log(x), x),
        0,
        1,
        limit=1,
        full_output=1,
        complex_func=True,
    )
    assert len(info["real"]) == 2 and len(info["imag"]) == 1


def test_double_integral():
    def f(y, x, k):
        return math.exp(-k * y) * x * x

    params = f, 0, 1, lambda x: x * x, math.inf
    result, error = integrate.dblquad(*params, args=(3,))
    expected, _ = ref.dblquad(*params, args=(3,))
    assert result == pytest.approx(expected, abs=1e-11)
    assert 0 < error < 1.5e-8


def test_triple_integral():
    def f(z, y, x, k):
        return (y + x * z) * k

    params = (
        f,
        0,
        2,
        0,
        lambda x: x * x,
        lambda x, y: y - x,
        lambda x, y: 3 * x + y,
    )
    result, error = integrate.tplquad(*params, args=(2,))
    expected, _ = ref.tplquad(*params, args=(2,))
    assert result == pytest.approx(expected, abs=1e-11)
    assert error < 1e-10


def test_nquad_options():
    calls = []

    def f(y, x, k):
        calls.append((y, x))
        return 2 if y < x * k else 1

    ranges = [lambda x, k: (0, 1 + x * k), (0, 1)]
    opts = [lambda x, k: {"points": [k * x]}, {"epsrel": 1e-10}]
    params = f, ranges, (0.5,), opts
    result, error, info = integrate.nquad(*params, full_output=True)
    assert info["neval"] == len(calls)
    expected, _, stats = ref.nquad(*params, full_output=True)
    assert abs(result - expected) < error
    assert result == pytest.approx(1.5)
    assert stats == info
    with pytest.raises(ValueError):
        integrate.nquad(f, [])
    with pytest.raises(ValueError):
        integrate.nquad(f, ranges, opts=[{}])
    with pytest.raises(NotImplementedError):
        integrate.nquad(f, ranges, opts={"complex_func": True})
