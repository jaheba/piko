"""Smoothing penalty and generalized cross-validation."""

import numpy as np
import pytest
from piko.science import interpolate as itp
from scipy import interpolate as ref


@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("lam", [0.0, 1.0e-6, 0.5, 20.0, None])
@pytest.mark.parametrize("weighted", [True, False])
def test_smoothing(axis, lam, weighted):
    rng = np.random.default_rng(42)
    x = np.cumsum(rng.uniform(0.25, 1.25, 32))
    w = rng.uniform(0.5, 2.0, x.size).tolist() if weighted else None
    y = np.sin(x[:, None, None]) + rng.normal(scale=0.25, size=(x.size, 2, 2))
    y = np.moveaxis(y, 0, axis)
    a = itp.make_smoothing_spline(x.tolist(), y.tolist(), w, lam, axis=axis)
    b = ref.make_smoothing_spline(x, y, w, lam, axis=axis)
    assert a.axis == b.axis and a.k == b.k == 3
    np.testing.assert_array_equal(a.t.tolist(), b.t)
    tol = 1.0e-6 if lam is None else 2.0e-11
    np.testing.assert_allclose(a.c.tolist(), b.c, rtol=tol, atol=tol)
    sample = np.linspace(x[0], x[-1], 100)
    np.testing.assert_allclose(
        a(sample.tolist()).tolist(), b(sample), rtol=tol, atol=tol
    )
    np.testing.assert_allclose(
        a([x[0], x[-1]], nu=2).tolist(), 0.0, atol=1.0e-12
    )


def test_weight_scaling_and_limits():
    x = np.arange(21, dtype=float)
    y = np.sin(x) + 0.2 * x
    f = itp.make_smoothing_spline
    a = f(x.tolist(), y.tolist(), lam=0.5)
    b = f(x.tolist(), y.tolist(), w=[4] * len(x), lam=2.0)
    np.testing.assert_allclose(a.c.tolist(), b.c.tolist(), atol=1.0e-12)
    c = f(x.tolist(), y.tolist(), lam=1.0e15)
    line = np.polyval(np.polyfit(x, y, 1), x)
    np.testing.assert_allclose(c(x.tolist()).tolist(), line, atol=1.0e-8)
    d = f(x.tolist(), x.tolist())
    np.testing.assert_allclose(d(x.tolist()).tolist(), x, atol=1.0e-11)


def test_gcv_trace():
    from piko.science.interpolate._smoothing import _solve, _trace

    rng = np.random.default_rng(42)
    n = 21
    r = rng.uniform(3.0, 4.0, n)
    off = rng.uniform(0.0, 0.5, n - 1)
    gram = (
        rng.uniform(4.0, 6.0, n),
        rng.uniform(-1.0, 1.0, n - 1),
        rng.uniform(0.0, 1.0, n - 2),
    )
    for lam in [1.0e-12, 1.0, 1.0e12]:
        d, e, f = r + lam * gram[0], off + lam * gram[1], lam * gram[2]
        matrix = (
            np.diag(d)
            + np.diag(e, 1)
            + np.diag(e, -1)
            + np.diag(f, 2)
            + np.diag(f, -2)
        )
        b = (
            np.diag(gram[0])
            + np.diag(gram[1], 1)
            + np.diag(gram[1], -1)
            + np.diag(gram[2], 2)
            + np.diag(gram[2], -2)
        )
        rhs = [1.0] * n
        _solve(d, e, f, rhs)
        np.testing.assert_allclose(matrix @ rhs, 1.0)
        assert _trace(d, e, f, gram, r, off, lam) == pytest.approx(
            np.trace(np.linalg.solve(matrix, b)), rel=1.0e-13
        )


def test_automatic_smoothing_time_units():
    rng = np.random.default_rng(42)
    n = 250
    signal = np.sin(np.arange(n) * 12 / n)
    y = (signal + rng.normal(scale=0.1, size=n)).tolist()
    results = []
    for step in (1.0e-4, 1.0e-6, 1.0e-8):
        sites = (np.arange(n) * step).tolist()
        values = itp.make_smoothing_spline(sites, y)(sites).tolist()
        results.append(values)
        assert np.mean((signal - values) ** 2) < 0.002
    np.testing.assert_allclose(results[0], results[1], atol=2.0e-6)
    np.testing.assert_allclose(results[0], results[2], atol=2.0e-6)


def test_invalid_smoothing():
    with pytest.raises(ValueError):
        itp.make_smoothing_spline(range(4), range(4))
    with pytest.raises(ValueError):
        itp.make_smoothing_spline(range(5), range(5), lam=-1.0)
    with pytest.raises(ValueError):
        itp.make_smoothing_spline(range(5), range(5), w=[1, 1, 1, 0, 1])
