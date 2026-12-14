"""Cross-check B-splines with local support, repeated knots and tensor coefficients."""

import numpy as np
import pytest
from piko.science import interpolate as itp
from scipy import interpolate as ref

from piko import np as pnp


def close(x, y, rtol=1.0e-11, atol=1.0e-11):
    assert x.shape == np.shape(y)
    assert x.dtype == str(y.dtype)
    np.testing.assert_allclose(
        np.asarray(x.tolist()).reshape(x.shape),
        y,
        rtol=rtol,
        atol=atol,
        equal_nan=True,
    )


@pytest.mark.parametrize("k", range(7))
@pytest.mark.parametrize("mode", [True, False, "periodic"])
@pytest.mark.parametrize("axis", [0, 1, -1])
def test_basis(k, mode, axis):
    rng = np.random.default_rng(42)
    knots = [0.0] * (k + 1) + [0.1, 0.2, 0.6, 0.7, 0.8] + [1.0] * (k + 1)
    n = len(knots) - k - 1
    data = rng.normal(size=(n, 2, 3))
    if axis < 0:
        data = data + 1j * rng.normal(size=data.shape)
    data = np.moveaxis(data, 0, axis)
    a = itp.BSpline(knots, data.tolist(), k, extrapolate=mode, axis=axis)
    b = ref.BSpline(knots, data, k, extrapolate=mode, axis=axis)
    close(a.c, b.c)
    assert a.axis == b.axis and a.k == b.k
    points = np.array([[0, 0.1, 0.25, 0.6, 1], [0.5, 0.9, 0.99, 1.1, -0.05]])
    for nu in range(k + 2):
        close(a(points.tolist(), nu), b(points, nu), atol=1.0e-7)
        close(a(0.77, nu), b(0.77, nu), atol=1.0e-7)
    for nu in range(min(k, 2) + 1):
        for method in ["derivative", "antiderivative"]:
            x, y = getattr(a, method)(nu), getattr(b, method)(nu)
            close(x.t, y.t)
            close(x.c, y.c)
            close(x(points.tolist()), y(points))
    if axis >= 0:
        for i, j in [(-2.2, 3.8), (1.0, 0.0), (0.12, 0.23), (-2.0, -1.0)]:
            close(a.integrate(i, j), b.integrate(i, j), atol=1.0e-8)


@pytest.mark.parametrize("k", range(6))
@pytest.mark.parametrize("mode", [True, False, "periodic"])
def test_design_matrix(k, mode):
    t = [0.0] * (k + 1) + [0.2, 0.4, 0.7] + [1.0] * (k + 1)
    points = np.linspace(-0.2, 1.2, 31) if mode else np.linspace(0, 1, 31)
    a = itp.BSpline.design_matrix(points.tolist(), t, k, mode)
    b = ref.BSpline.design_matrix(points, t, k, mode)
    assert a.format == "csr" and a.nnz == b.nnz == len(points) * (k + 1)
    close(a.indptr, b.indptr)
    close(a.indices, b.indices)
    close(a.data, b.data)
    coeff = pnp.arange(a.shape[1], dtype=float)
    spline = itp.BSpline(t, coeff, k, mode)
    close(a @ coeff, ref.BSpline(t, coeff.tolist(), k, mode)(points))
    assert spline.tck[2] == k
    close(spline(points.tolist()), b @ np.arange(a.shape[1]))


@pytest.mark.parametrize(
    "t", [[0, 1], [0, 0, 1], [0, 1, 2, 3], [0, 0, 0, 1, 2, 3]]
)
def test_single_basis(t):
    x = np.linspace(-0.2, 3.2, 61)
    a = itp.BSpline.basis_element(t)
    b = ref.BSpline.basis_element(t)
    close(a.t, b.t)
    close(a.c, b.c)
    close(a(x.tolist()), b(x))


@pytest.mark.parametrize("k", range(6))
@pytest.mark.parametrize("x", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_knot_insertion(k, x):
    t = [0.0] * (k + 1) + [0.25, 0.5, 0.75] + [1.0] * (k + 1)
    y = np.arange((len(t) - k - 1) * 2).reshape(2, -1)
    a = itp.BSpline(t, y.tolist(), k, axis=1)
    b = ref.BSpline(t, y, k, axis=1)
    old = a.c.tolist()
    p, q = a.insert_knot(x, 2), b.insert_knot(x, 2)
    close(p.t, q.t)
    close(p.c, q.c)
    query = np.linspace(0.01, 0.99, 100)
    close(p(query.tolist()), b(query))
    assert a.c.tolist() == old


def test_repeated_and_unclamped():
    for t in [[0, 0, 0, 1, 1, 2, 2, 2], list(range(8))]:
        a = itp.BSpline(t, [1, 3, 2, 4, 0], 2)
        b = ref.BSpline(t, [1, 3, 2, 4, 0], 2)
        points = [-0.1, 0.5, 1.0, 1.5, 2.0, 4.0, 5.2]
        for nu in range(3):
            close(a(points, nu), b(points, nu))
        for mode in [True, False, "periodic"]:
            close(a.integrate(-3, 6, mode), b.integrate(-3, 6, mode))
    with pytest.raises(ValueError):
        itp.BSpline([0, 0, 0, 1, 1, 2, 2, 2], [1, 3, 2, 4, 0], 2).derivative(2)


def test_complex_and_invalid():
    a = itp.BSpline([0, 0, 1, 1], [1 + 2j, 3j], 1)
    assert a.integrate(0.0, 1.0).item() == pytest.approx(0.5 + 2.5j)
    for t, c, k in [
        ([0, 0, 1], [1, 2], 1),
        ([0, 0, 1, 1], [1], 1),
        ([0, 1, 0, 1], [1, 2], 1),
        ([0, 0, 0, 0], [1, 2], 1),
    ]:
        with pytest.raises(ValueError):
            itp.BSpline(t, c, k)
    with pytest.raises(ValueError):
        a.insert_knot(2.0)
    with pytest.raises(ValueError):
        a.derivative(2)
    with pytest.raises(ValueError):
        itp.BSpline.design_matrix([2.0], [0, 0, 1, 1], 1)
