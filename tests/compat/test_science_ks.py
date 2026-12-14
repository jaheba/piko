"""Exact, approximate and limiting Kolmogorov-Smirnov tests."""

import math
import warnings
from itertools import combinations

import numpy as np
import pytest
from piko.science import special, stats
from scipy import special as sp
from scipy import stats as ref

from piko import np as p


def _check(actual, expected):
    for field in (
        "statistic",
        "pvalue",
        "statistic_location",
        "statistic_sign",
    ):
        a, b = getattr(actual, field), getattr(expected, field)
        np.testing.assert_allclose(
            a.tolist() if hasattr(a, "tolist") else a,
            b,
            atol=2e-14,
            rtol=3e-11,
        )


@pytest.mark.parametrize("method", ["auto", "exact", "asymp", "approx"])
@pytest.mark.parametrize("alternative", ["greater", "less", "two-sided"])
def test_one(method, alternative):
    rng = np.random.default_rng(42)
    for n in [1, 2, 4, 9, 15, 50, 130, 141, 220, 512]:
        x = rng.normal(1.5, 2, n).tolist()
        kw = {"method": method, "alternative": alternative}
        expect = ref.ks_1samp(x, ref.norm.cdf, args=(1.5, 2), **kw)
        _check(stats.ks_1samp(x, stats.norm(1.5, 2).cdf, **kw), expect)
        _check(stats.kstest(x, "norm", args=(1.5, 2), **kw), expect)


@pytest.mark.parametrize("method", ["auto", "exact", "asymp"])
@pytest.mark.parametrize("alternative", ["greater", "less", "two-sided"])
def test_two(method, alternative):
    rng = np.random.default_rng(42)
    for n, m in [(2, 2), (3, 7), (50, 50), (20, 13), (67, 75), (512, 300)]:
        x = rng.normal(1.5, 2, n).tolist()
        y = rng.normal(1.4, 1, m).tolist()
        kw = {"method": method, "alternative": alternative}
        expected = ref.ks_2samp(x, y, **kw)
        _check(stats.ks_2samp(x, y, **kw), expected)
        _check(stats.kstest(x, y, **kw), expected)


@pytest.mark.parametrize("axis", [None, 0, 1, -1])
@pytest.mark.parametrize("policy", ["omit", "propagate"])
def test_axis(axis, policy):
    x, y = np.random.default_rng(424).normal(size=(2, 7, 9))
    x[1, 2] = y[2, 3] = np.nan
    kw = {"axis": axis, "nan_policy": policy, "keepdims": True}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        _check(
            stats.ks_2samp(x.tolist(), y.tolist(), **kw),
            ref.ks_2samp(x, y, **kw),
        )
        _check(
            stats.kstest(x.tolist(), "norm", **kw), ref.kstest(x, "norm", **kw)
        )


@pytest.mark.parametrize("n,m", [(3, 4), (5, 5), (5, 2), (1, 4)])
@pytest.mark.parametrize("alternative", ["greater", "less", "two-sided"])
def test_path_counts(n, m, alternative):
    # Enumerate all label permutations and count equally extreme paths.
    rows = []
    for group in combinations(range(n + m), n):
        x = list(group)
        y = [j for j in range(n + m) if j not in group]
        delta = 0
        high = low = 0
        for j in range(n + m):
            delta += m if j in group else -n
            high = max(high, delta)
            low = max(low, -delta)
        d = {"greater": high, "less": low, "two-sided": max(high, low)}[
            alternative
        ]
        rows.append((x, y, d))
    for x, y, d in rows:
        prob = sum(value >= d for _, _, value in rows) / len(rows)
        assert stats.ks_2samp(x, y, alternative).pvalue == pytest.approx(
            prob, rel=1e-14
        )


@pytest.mark.parametrize("n", [1, 2, 7, 32, 100, 150, 500, 2000, 1000001])
def test_smirnov(n):
    x = np.linspace(0, 1, 25)
    np.testing.assert_allclose(
        special.smirnov(n, x.tolist()).tolist(),
        sp.smirnov(n, x),
        rtol=3e-12,
        atol=1e-305,
    )
    probs = [0, 1e-50, 1e-10, 0.01, 0.2, 0.5, 0.9, 0.99999, 1]
    d = special.smirnovi(n, probs)
    np.testing.assert_allclose(
        d.tolist(), sp.smirnovi(n, probs), rtol=1e-10, atol=1e-14
    )
    np.testing.assert_allclose(
        special.smirnov(n, d).tolist(), probs, rtol=1e-10, atol=1e-15
    )


@pytest.mark.parametrize("n", [2100, 4500, 16384])
def test_large_smirnov(n):
    x = np.array([0.03, 0.2, 0.9, 1.8, 5.0, 12.0, 18.0]) / math.sqrt(n)
    np.testing.assert_allclose(
        special.smirnov(n, x.tolist()).tolist(), sp.smirnov(n, x), rtol=2e-12
    )
    d = special.smirnovi(n, 0.2)
    assert sp.smirnov(n, d) == pytest.approx(0.2, rel=1.0e-12)


def test_separated_and_close_samples():
    x = list(range(10000))
    assert stats.ks_2samp(x, list(range(9000, 18999))).pvalue == 0.0
    assert stats.ks_2samp(x, x[:-1], alternative="less").pvalue > 0.99


def test_kolmogorov():
    x = [
        -1.0,
        0.0,
        1e-6,
        0.2,
        0.6,
        0.85,
        1.0,
        2.0,
        5.0,
        12.0,
        math.inf,
        math.nan,
    ]
    out = p.empty(len(x))
    assert special.kolmogorov(x, out=out) is out
    np.testing.assert_allclose(out.tolist(), sp.kolmogorov(x), rtol=1e-14)
    probs = [
        -1,
        0.0,
        1e-300,
        1e-100,
        1e-4,
        0.1,
        0.5,
        0.9,
        1.0 - 1e-12,
        1.0,
        1.1,
    ]
    np.testing.assert_allclose(
        special.kolmogi(probs).tolist(), sp.kolmogi(probs), rtol=2e-13
    )
    for f in [special.smirnov, special.smirnovi]:
        assert math.isnan(f(0, 0.1))
        assert math.isnan(f(5, -1))


def test_ties_and_errors():
    for x, y in [
        ([1, 1, 2, 3], [0, 1, 2, 2]),
        ([0, 2], [1, 1]),
        ([1, 1], [1, 1]),
        ([1, 2, 3], [1, 2, 3]),
    ]:
        _check(stats.ks_2samp(x, y), ref.ks_2samp(x, y))
    _check(
        stats.ks_1samp([0.25, 0.75], lambda x: x),
        ref.ks_1samp([0.25, 0.75], lambda x: x),
    )
    with pytest.raises(ValueError):
        stats.kstest([1, 2], "unknown")
    with pytest.raises(ValueError):
        stats.ks_2samp([1, 2], [1], method="approx")
    with pytest.raises(ValueError):
        stats.ks_1samp([1, 2], lambda x: x)
    with pytest.raises(ValueError):
        stats.ks_1samp([1, 2], lambda x: 0.2)
    with pytest.raises(TypeError):
        stats.ks_1samp([1, 2], "norm")
    with pytest.raises(ValueError):
        stats.kstest([1, 2], "norm", method="wrong")
    with pytest.raises(NotImplementedError):
        stats.kstest("norm", "norm")
