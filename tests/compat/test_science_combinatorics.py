"""Combinatorial functions and the real beta continuation."""

import math

import numpy as np
import pytest
from piko.science import special as s
from scipy import special as ref

from piko import np as p


@pytest.mark.parametrize("name", ["beta", "betaln", "binom"])
def test_real(name):
    x = np.array(
        [
            -5.0,
            -4.1,
            -3.0,
            -2.0,
            -1.0,
            -0.1,
            -0.0,
            0.0,
            0.1,
            0.5,
            1.0,
            2.0,
            3.0,
            5.0,
            8.0,
            np.nan,
        ]
    )
    y = np.array(
        [-6.0, -3.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 7.0, 100.0]
    )[:, None]
    out = p.empty((len(x), len(y))).T
    assert getattr(s, name)(y.tolist(), x.tolist(), out=out) is out
    np.testing.assert_allclose(
        out.tolist(), getattr(ref, name)(y, x), rtol=3e-13, atol=2e-14
    )
    assert getattr(s, name)(1.5, 0.5) == pytest.approx(
        getattr(ref, name)(1.5, 0.5)
    )


@pytest.mark.parametrize("name", ["comb", "perm", "binom"])
def test_counts(name):
    n = np.arange(0.0, 201.0, 3.0)[:, None]
    k = np.arange(0.0, 210.0, 2.0)
    np.testing.assert_allclose(
        getattr(s, name)(n.tolist(), k.tolist()).tolist(),
        getattr(ref, name)(n, k),
        rtol=5.0e-13,
    )


@pytest.mark.parametrize("ordered", [False, True])
def test_exact(ordered):
    fn = s.perm if ordered else s.comb
    reference = ref.perm if ordered else ref.comb
    for n, k in [
        (3, 2),
        (4, 7),
        (8, 0),
        (7, -2),
        (-2, 3),
        (1000, 501),
        (3.0, 1.0),
    ]:
        assert fn(n, k, exact=True) == reference(n, k, exact=True)
    with pytest.raises(ValueError):
        fn(1.5, 1, exact=True)
    with pytest.raises((ValueError, TypeError)):
        fn([1, 2], 1, exact=True)


@pytest.mark.parametrize("exact", [False, True])
def test_repeated(exact):
    for n, k in [(0, 0), (0, 1), (3, 4), (12, 32), (32, 12)]:
        assert s.comb(n, k, exact=exact, repetition=True) == pytest.approx(
            ref.comb(n, k, exact=exact, repetition=True)
        )


@pytest.mark.parametrize("k", [1, 2, 3, 7, 50])
@pytest.mark.parametrize("exact", [False, True])
def test_factorials(k, exact):
    n = np.array([[-5, 0, 1, 2, 7, 9], [5, 4, 0, 177, 500, 9]])
    x = p.asarray(n.tolist())[:, ::-1]
    result = s.factorialk(x, k, exact=exact)
    expected = ref.factorialk(n[:, ::-1], k, exact=exact)
    if exact:
        assert result.tolist() == expected.tolist()
        assert result.dtype.name == expected.dtype.name
    else:
        np.testing.assert_allclose(result.tolist(), expected, rtol=2.0e-13)
    if k == 1:
        assert s.factorial(x, exact=exact).tolist() == result.tolist()
    if k == 2:
        assert s.factorial2(x, exact=exact).tolist() == result.tolist()
    assert s.factorialk(17, k, exact) == pytest.approx(
        math.prod(range(17, 0, -k))
    )


def test_domains():
    assert s.factorial(200, exact=True) == math.factorial(200)
    assert s.factorial(2.5) == pytest.approx(math.gamma(3.5))
    assert s.factorial(-0.2) == 0.0
    assert s.factorial2(-1, True) == 0
    assert s.factorial([5, 2, 3], True).dtype.name == "int64"
    for k in (0, -1, 1.5):
        with pytest.raises(ValueError):
            s.factorialk(10, k)
    with pytest.raises(ValueError):
        s.factorial(2.0, exact=True)
    with pytest.raises(ValueError):
        s.factorial2(0.5)
    with pytest.raises(NotImplementedError):
        s.factorial(3, extend="complex")
