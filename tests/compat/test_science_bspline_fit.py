"""Banded interpolation and weighted B-spline fitting."""

import numpy as np
import pytest
from piko.science import interpolate as itp
from piko.science.linalg import LinAlgError
from scipy import interpolate as ref


def compare(actual, expected, rtol=5.0e-10, atol=5.0e-11):
    assert actual.shape == expected.shape and actual.dtype == str(
        expected.dtype
    )
    np.testing.assert_allclose(actual.tolist(), expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("k", range(7))
@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("periodic", [True, False])
def test_interpolation(k, axis, periodic):
    rng = np.random.default_rng(42)
    x = np.cumsum(rng.uniform(0.25, 1.25, 17))
    y = rng.normal(size=(len(x), 2, 3))
    if axis < 0:
        y = y + 1j * rng.normal(size=y.shape)
    if periodic:
        y[-1] = y[0]
    y = np.moveaxis(y, 0, axis)
    kw = {"k": k, "axis": axis, "bc_type": "periodic" if periodic else None}
    a = itp.make_interp_spline(x.tolist(), y.tolist(), **kw)
    if periodic and np.iscomplexobj(y) and k >= 2:
        # SciPy 1.18 discards the imaginary component in the periodic
        # coefficient buffer. Interpolation is linear in the sample values.
        b = ref.make_interp_spline(x, y.real, **kw)
        imag = ref.make_interp_spline(x, y.imag, **kw)
        b.c = b.c + 1j * imag.c
    else:
        b = ref.make_interp_spline(x, y, **kw)
    assert a.axis == b.axis and a.extrapolate == b.extrapolate
    compare(a.t, b.t)
    compare(a.c, b.c)
    compare(a(x.tolist()), y)
    points = np.linspace(x[0] - 1, x[-1] + 1, 200)
    for nu in range(min(k, 2) + 1):
        compare(a(points.tolist(), nu), b(points, nu), atol=5.0e-9)


@pytest.mark.parametrize("k", [2, 3, 4, 5])
@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_small_periodic(n, k):
    x = np.arange(n, dtype=float)
    y = x.copy()
    y[-1] = y[0]
    a = itp.make_interp_spline(x.tolist(), y.tolist(), k=k, bc_type="periodic")
    b = ref.make_interp_spline(x, y, k=k, bc_type="periodic")
    compare(a.t, b.t)
    compare(a.c, b.c)


@pytest.mark.parametrize(
    "boundary",
    [
        "clamped",
        "natural",
        "not-a-knot",
        ("natural", "clamped"),
        ([(1, [2.0, 3.0])], [(2, [1.0, 0.0])]),
    ],
)
def test_boundaries(boundary):
    x = np.linspace(0, 4, 11)
    y = np.array([np.sin(x), np.exp(x)])
    a = itp.make_interp_spline(
        x.tolist(), y.tolist(), axis=1, bc_type=boundary
    )
    b = ref.make_interp_spline(x, y, axis=1, bc_type=boundary)
    compare(a.t, b.t)
    compare(a.c, b.c)
    compare(a([0.5, 2.0, 3.5]), b([0.5, 2.0, 3.5]))


@pytest.mark.parametrize("method", ["qr", "norm-eq"])
@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("k", range(1, 6))
def test_lsq(method, axis, k):
    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 3.0, 100)
    t = [0.0] * (k + 1) + [0.3, 0.7, 0.95, 1.4, 1.9, 2.1] + [3.0] * (k + 1)
    w = rng.uniform(0.3, 1.4, len(x))
    y = rng.normal(size=(len(x), 2, 3))
    if axis < 0:
        y = y + 1j * rng.normal(size=y.shape)
    y = np.moveaxis(y, 0, axis)
    a = itp.make_lsq_spline(
        x.tolist(), y.tolist(), t, k=k, axis=axis, w=w.tolist(), method=method
    )
    b = ref.make_lsq_spline(x, y, t, k=k, axis=axis, w=w, method=method)
    assert a.axis == b.axis
    compare(a.c, b.c)
    compare(a(x.tolist()), b(x))
    design = ref.BSpline.design_matrix(x, t, k).toarray()
    residual = np.moveaxis(
        np.array(a(x.tolist()).tolist()) - y, axis, 0
    ).reshape(len(x), -1)
    np.testing.assert_allclose(
        design.T @ ((w * w)[:, None] * residual), 0.0, atol=5e-12
    )


def test_repeated_sites_and_explicit_knots():
    x = [0.0, 1.0, 2.0, 3.0, 4.0]
    t = [0.0] * 4 + [2.0] + [4.0] * 4
    a = itp.make_interp_spline(x, x, t=t)
    b = ref.make_interp_spline(x, x, t=t)
    compare(a.c, b.c)
    x = [0.0, 1.0, 2.0, 2.0, 3.0, 4.0]
    y = [1.0, 2.0, 3.0, 5.0, 4.0, 5.0]
    a = itp.make_lsq_spline(x, y, t)
    b = ref.make_lsq_spline(x, y, t)
    compare(a.c, b.c)


def test_errors():
    for kwargs in [
        {"bc_type": "periodic"},
        {"bc_type": "bad"},
        {"k": -1},
        {"k": 4},
        {"bc_type": ([(1, 0)], None)},
    ]:
        with pytest.raises(ValueError):
            itp.make_interp_spline([0, 1, 2, 3], [0, 2, 4, 6], **kwargs)
    with pytest.raises(ValueError):
        itp.make_interp_spline([0, 1, 2, 3], [0, 2, np.nan, 6])
    with pytest.raises(ValueError):
        itp.make_lsq_spline(
            [0, 1, 2, 3], [0, 2, 4, 6], [0] * 4 + [3] * 4, w=[1]
        )
    with pytest.raises(LinAlgError):
        itp.make_lsq_spline(
            [0, 1, 2, 3], [0, 2, 4, 6], [0] * 4 + [3] * 4, w=[0] * 4
        )
