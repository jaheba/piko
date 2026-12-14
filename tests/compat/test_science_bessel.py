"""Real Bessel functions, scaling and cancellation near oscillatory zeros."""

import math

import numpy as np
import pytest
from piko.science import signal, special
from scipy import special as ref

from piko import np as pnp

_NAMES = (
    "j0",
    "j1",
    "y0",
    "y1",
    "i0",
    "i0e",
    "i1",
    "i1e",
    "k0",
    "k0e",
    "k1",
    "k1e",
)


@pytest.mark.parametrize("name", _NAMES)
def test_domains_and_branches(name):
    x = np.r_[
        np.linspace(-30, 30, 501),
        np.logspace(-280, 2.7, 300),
        -np.inf,
        np.inf,
        np.nan,
        [
            np.nextafter(v, direction)
            for v in range(2, 21)
            for direction in (np.inf, 0.0)
        ],
    ]
    expected = getattr(ref, name)(x)
    f = getattr(special, name)
    actual = f(x.tolist())
    atol = 3e-15 if name[0] in "jy" else 0
    np.testing.assert_allclose(
        actual.tolist(), expected, rtol=6e-14, atol=atol
    )
    for v in [0.0, 1.5, 2.0, 4.0, 19.0, 20.0, 30.0]:
        np.testing.assert_allclose(
            f(v), getattr(ref, name)(v), rtol=1e-13, atol=1e-15
        )


@pytest.mark.parametrize("name", _NAMES)
def test_output(name):
    x = pnp.array([[0.5, 1.0, 2.0], [3.5, 4.0, 25.0]], dtype="float32").T
    expected = getattr(ref, name)(np.array(x.tolist()))
    result = getattr(special, name)(x, out=x)
    assert result is x
    np.testing.assert_allclose(x.tolist(), expected, rtol=1e-6)


@pytest.mark.parametrize(
    ("x", "j", "y"),
    [
        (1e20, 6.698009040703424e-12, -7.95068198242545e-11),
        (1e300, -7.860673062724093e-151, -1.3681360450342481e-151),
        (1e308, -2.4706564120790077e-155, 7.586687955241802e-155),
    ],
)
def test_large_phase(x, j, y):
    # Independent reference values evaluated with 80-digit arithmetic.
    assert special.j0(x) == pytest.approx(j, rel=3e-15, abs=0)
    assert special.j1(x) == pytest.approx(y, rel=3e-15, abs=0)
    assert special.y0(x) == pytest.approx(y, rel=3e-15, abs=0)
    assert special.y1(x) == pytest.approx(-j, rel=3e-15, abs=0)


def test_scaling():
    assert special.i0(713.0) == pytest.approx(6.705128263670996e307, rel=3e-15)
    assert special.i1(-713.0) == pytest.approx(
        -6.700424559186402e307, rel=3e-15
    )
    assert special.i1(714.0) == math.inf
    for x in [1e-120, 0.5, 2.5, 15.0, 20.0, 120.0, 1000.0, 1e150, 1e305]:
        # Wronskian identity preserves relative accuracy in both tails.
        value = special.i0e(x) * special.k1e(x) + special.i1e(x) * special.k0e(
            x
        )
        assert value * x == pytest.approx(1.0, abs=5e-15)


@pytest.mark.parametrize("beta", [5.0, 25.0, -35.0, 1000.0, 1e120, 1e305])
def test_kaiser(beta):
    window = signal.windows.kaiser(101, beta)
    assert window[50] == 1
    assert min(window.tolist()) >= 0
    assert window.tolist() == window[::-1].tolist()
    t = np.arange(-50, 51) / 50
    rate = abs(beta)
    u = rate * np.sqrt(1 - t * t)
    expected = ref.i0e(u) / ref.i0e(rate) * np.exp(u - rate)
    np.testing.assert_allclose(
        window.tolist(), expected, rtol=4e-13, atol=1e-300
    )
