"""Symmetric integrals, Legendre forms and Jacobi elliptic functions."""

import math

import numpy
import pytest
from piko.science import special
from scipy import special as reference

from piko import np


def check(actual, expected):
    numpy.testing.assert_allclose(
        actual.tolist() if isinstance(actual, np.ndarray) else actual,
        expected,
        rtol=2e-12,
        atol=2e-14,
    )


@pytest.mark.parametrize("name", ["ellipk", "ellipkm1", "ellipe"])
def test_complete(name):
    x = [
        -math.inf,
        -100,
        -1,
        -0.5,
        0,
        1e-250,
        0.3,
        0.97,
        1 - 1e-13,
        1,
        1.1,
        math.inf,
        math.nan,
    ]
    check(getattr(special, name)(x), getattr(reference, name)(x))


@pytest.mark.parametrize("name", ["ellipkinc", "ellipeinc"])
def test_incomplete(name):
    phi = numpy.linspace(-5, 5, 45)[:, None]
    m = [-1e3, -5, -0.001, 0, 0.4, 0.99, 1.0, 2.0, math.nan]
    check(getattr(special, name)(phi, m), getattr(reference, name)(phi, m))


@pytest.mark.parametrize(
    "name,n",
    [
        ("elliprf", 3),
        ("elliprd", 3),
        ("elliprg", 3),
        ("elliprc", 2),
        ("elliprj", 4),
    ],
)
def test_carlson(name, n):
    rng = numpy.random.default_rng(42)
    args = [
        numpy.exp(rng.uniform(-12, 12, size=(160, 1))) for _ in range(n - 1)
    ] + [[0.01, 0.5, 1, 5, 35]]
    func = getattr(special, name)
    ref = getattr(reference, name)
    out = np.empty((160, 5))
    assert func(*args, out=out) is out
    check(out, ref(*args))
    for x in [0, -1, math.inf, math.nan]:
        for i in range(n):
            values = [1.0] * n
            values[i] = x
            check(func(*values), ref(*values))


def test_principal_values():
    check(special.elliprc([0, 1, 5], -2), reference.elliprc([0, 1, 5], -2))
    check(
        special.elliprj([0, 1, 5], 2, 4, -3),
        reference.elliprj([0, 1, 5], 2, 4, -3),
    )
    assert special.elliprg(0, 0, 4) == 1
    assert special.elliprf(0, 1, 0) == math.inf
    assert special.elliprd(0, 0, 1) == math.inf
    assert special.elliprf(1e-300, 1e-300, 1e-300) == pytest.approx(1e150)
    assert special.elliprg(1e300, 1e300, 1e300) == pytest.approx(1e150)
    assert special.elliprd(1e-300, 1e-300, 1e-300) == math.inf


@pytest.mark.parametrize("m", [0, 0.1, 0.5, 0.99, 1, -1, 1.1])
def test_jacobi(m):
    u = numpy.linspace(-12, 12, 120)
    out = np.empty((len(u),))
    values = special.ellipj(u, m, out=(None, out, None, None))
    assert values[1] is out
    for v, r in zip(values, reference.ellipj(u, m), strict=True):
        check(v, r)
    with pytest.raises(ValueError):
        special.ellipj(1, 0.5, out=(out,))


def test_jacobi_invalid_output_leaves_earlier_arrays_unchanged():
    out = np.zeros(2)
    with pytest.raises(ValueError, match="output shape"):
        special.ellipj([1, 2], 0.5, out=(out, None, None, np.empty(3)))
    assert out.tolist() == [0, 0]


def test_widely_separated_exponents():
    # 100-digit reference values. The unscaled products for RD overflow,
    # but scaling all inputs by the maximum loses the smallest arguments.
    assert special.elliprf(1e240, 1e-120, 1e-220) == pytest.approx(
        (math.log(4) + 180 * math.log(10)) * 1e-120, rel=1e-13, abs=0
    )
    assert special.elliprd(1e240, 1e-90, 1e-130) == pytest.approx(
        3e-10, rel=1e-13, abs=0
    )
    assert special.elliprg(
        7.02093709e-178, 4.31257650e-169, 8.17787862e-155
    ) == pytest.approx(4.521581200199977e-78, rel=1e-13, abs=0)
    assert special.elliprc(3.61137534e-82, -4.04022576e239) == pytest.approx(
        4.703603239026138e-281, rel=1e-13, abs=0
    )
    assert special.elliprj(
        8.68802373e-90, 2.24510479e-1, 2.061792e-245, -1.45678932e-173
    ) == pytest.approx(6.695263143563865e95, rel=1e-12)


def test_quarter_period():
    m = 1 - 1e-14
    k = special.ellipk(m)
    for u in [-40, -k, 0.1, 1, k, 2 * k, 3 * k, 40]:
        sn, cn, dn, phi = special.ellipj(u, m)
        assert sn * sn + cn * cn == pytest.approx(1, abs=1e-14)
        assert dn * dn + m * sn * sn == pytest.approx(1, abs=1e-14)
        assert math.sin(phi) == pytest.approx(sn, abs=2e-14)
    assert special.ellipj(k, m)[2] == pytest.approx(
        math.sqrt(1 - m), abs=1e-16
    )
