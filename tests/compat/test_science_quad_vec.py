"""Array-valued adaptive quadrature and shared sample accounting."""

import math

import numpy as np
import pytest
from piko.science import integrate
from scipy import integrate as ref

from piko import np as pnp


@pytest.mark.parametrize("quadrature", [None, "gk15", "gk21"])
@pytest.mark.parametrize("norm", ["2", "max"])
@pytest.mark.parametrize(
    "bounds",
    [(0, 1), (3, -1), (0, math.inf), (-math.inf, 1), (-math.inf, math.inf)],
)
def test_tensor_values(bounds, norm, quadrature):
    calls = []

    def f(x, k):
        calls.append(x)
        return [
            [math.exp(-x * x), x * math.exp(-x * x)],
            [
                math.cos(x * k) * math.exp(-x * x),
                math.sin(x) * math.exp(-x * x) * 1j,
            ],
        ]

    def evaluate(x, k):
        return pnp.array(f(x, k)).T

    kwargs = {
        "args": (7,),
        "norm": norm,
        "quadrature": quadrature,
        "points": [-1, 0.2, 0.2, 5],
    }
    value, error, info = integrate.quad_vec(
        evaluate, *bounds, full_output=True, **kwargs
    )
    assert info.neval == len(calls)
    assert info.success and info.status == 0
    assert info.intervals.shape == (info.errors.size, 2)
    assert info.integrals.shape == (info.errors.size, 2, 2)
    result = np.array(value.tolist())
    np.testing.assert_allclose(
        np.sum(info.integrals.tolist(), axis=0), result, atol=2e-14
    )
    expected, _ = ref.quad_vec(
        lambda x, k: np.array(f(x, k)).T, *bounds, **kwargs
    )
    np.testing.assert_allclose(
        result, expected, rtol=1e-10, atol=max(error, 1e-13)
    )
    assert 0 < error < 1e-7


@pytest.mark.parametrize("kind", ["gk21", "gk15", "trapezoid"])
def test_rules_and_cache(kind):
    def f(x):
        return pnp.array([x * x, math.cos(x)])

    def norm(a):
        return max(abs(a).tolist())

    kwargs = {
        "quadrature": kind,
        "epsrel": 1e-5,
        "full_output": True,
        "norm": norm,
    }
    value, error, info = integrate.quad_vec(f, 0, 1, **kwargs)
    cold, err, missing = integrate.quad_vec(f, 0, 1, cache_size=0, **kwargs)
    assert info.success and missing.success
    assert missing.neval > info.neval
    assert err == error
    assert value.tolist() == cold.tolist()
    assert np.isnan(missing.integrals.tolist()).all()
    np.testing.assert_allclose(
        value.tolist(), [1 / 3, math.sin(1)], atol=error, rtol=1e-13
    )


def test_partial_eviction_and_discontinuity():
    def f(x):
        return [1 if x >= 0.3 else 0, math.cos(40 * x)]

    value, _, info = integrate.quad_vec(
        f, 0, 1, points=[0.3], cache_size=200, full_output=True
    )
    mask = np.isnan(info.integrals.tolist())
    assert mask.any() and not mask.all()
    np.testing.assert_allclose(
        value.tolist(), [0.7, math.sin(40) / 40], atol=1e-14
    )


@pytest.mark.parametrize("bounds", [(0, 1), (2, 2), (2, -2)])
def test_scalar(bounds):
    value, error = integrate.quad_vec(math.sin, *bounds)
    assert value == pytest.approx(
        math.cos(bounds[0]) - math.cos(bounds[1]), abs=max(error, 1e-14)
    )


def test_status():
    _, _, info = integrate.quad_vec(math.log, 0, 1, limit=1, full_output=True)
    assert not info.success and info.status == 1
    _, _, info = integrate.quad_vec(
        math.exp, 0, 1, epsrel=0, epsabs=1e-25, full_output=True
    )
    assert not info.success and info.status == 2
    _, _, info = integrate.quad_vec(lambda x: math.nan, 0, 1, full_output=True)
    assert not info.success and info.status == 3


def test_errors():
    for kwargs in [
        {"limit": -1},
        {"norm": "1"},
        {"quadrature": "left"},
        {"cache_size": -1},
    ]:
        with pytest.raises(ValueError):
            integrate.quad_vec(math.sin, 0, 1, **kwargs)
    with pytest.raises(ValueError, match="inconsistent"):
        integrate.quad_vec(lambda x: [1, 2] if x > 0.5 else [1], 0, 1)
    with pytest.raises(NotImplementedError):
        integrate.quad_vec(math.exp, 0, 1, workers=2)
    with pytest.raises(ValueError):
        integrate.quad_vec(math.exp, -math.inf, 1, quadrature="trapezoid")


def test_independent_channels_share_evaluations():
    frequencies = pnp.arange(1, 17)
    calls = []

    def f(t):
        calls.append(t)
        return pnp.cos(frequencies * t)

    result, err = integrate.quad_vec(f, 0, 1)
    np.testing.assert_allclose(
        result.tolist(), [math.sin(k) / k for k in range(1, 17)], atol=err
    )
    assert len(calls) < 16 * 21
