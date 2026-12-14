"""Check univariate interpolators against SciPy."""

import numpy
import pytest
from piko.science import interpolate
from scipy import interpolate as reference

from piko import np


def check(actual, expected):
    assert isinstance(actual, np.ndarray)
    assert actual.shape == expected.shape
    if actual.size:
        numpy.testing.assert_allclose(
            actual.tolist(), expected, rtol=1e-10, atol=2e-11
        )


@pytest.mark.parametrize(
    "kind", ["CubicSpline", "PchipInterpolator", "CubicHermiteSpline"]
)
@pytest.mark.parametrize("n", [2, 3, 4, 11])
@pytest.mark.parametrize("axis", [0, 1, -1])
def test_splines(kind, n, axis):
    rng = numpy.random.default_rng(42)
    x = numpy.cumsum(rng.uniform(0.5, 2, n))
    shape = [2, 3, 4]
    shape[axis] = n
    y = rng.normal(size=shape)
    args = [x, y]
    if kind == "CubicHermiteSpline":
        args.append(rng.normal(size=shape))
    spline = getattr(interpolate, kind)(*args, axis=axis)
    expected = getattr(reference, kind)(*args, axis=axis)
    check(spline.c, expected.c)
    check(spline.x, expected.x)
    points = rng.uniform(x[0] - 1, x[-1] + 1, (3, 4))
    for nu in range(5):
        check(spline(points, nu), expected(points, nu))
        check(spline.derivative(nu)(x), expected.derivative(nu)(x))
    check(spline.antiderivative(2)(points), expected.antiderivative(2)(points))
    check(spline(x[0]), expected(x[0]))
    check(spline([], extrapolate=False), expected([], extrapolate=False))
    for ext in (True, False, "periodic"):
        check(
            spline(points, extrapolate=ext), expected(points, extrapolate=ext)
        )
        check(
            spline.integrate(x[-1] + 0.5, x[0] - 0.5, extrapolate=ext),
            expected.integrate(x[-1] + 0.5, x[0] - 0.5, extrapolate=ext),
        )


@pytest.mark.parametrize("boundary", ["natural", "clamped", "not-a-knot"])
@pytest.mark.parametrize("n", [2, 3, 4, 25])
def test_boundaries(boundary, n):
    x = numpy.linspace(-2, 3, n)
    y = numpy.sin(x)
    spline = interpolate.CubicSpline(x, y, bc_type=boundary)
    expected = reference.CubicSpline(x, y, bc_type=boundary)
    check(spline.c, expected.c)
    check(spline.integrate(-2, 2), expected.integrate(-2, 2))


@pytest.mark.parametrize("degree", [0, 1, 3, 5])
def test_local_polynomial_queries(degree):
    knots = numpy.arange(65, dtype=float)
    c = numpy.arange(2 * (degree + 1) * 64 * 3).reshape(2, degree + 1, 64, 3)
    poly = interpolate.PPoly(c, knots, axis=1, extrapolate=False)
    oracle = reference.PPoly(c, knots, axis=1, extrapolate=False)
    # Retain a strided coefficient view and edit it after construction.
    poly.c = poly.c[:, ::-1, :, ::-1]
    oracle.c = oracle.c[:, ::-1, :, ::-1].copy()
    poly.c[-1, 63, 1, 0] = oracle.c[-1, 63, 1, 0] = -12
    queries = [0, 1.5, 32, 63.75, 64, 65, numpy.nan]
    for nu in range(degree + 2):
        check(poly(queries, nu), oracle(queries, nu))
        for point in queries:
            check(poly(point, nu), oracle(point, nu))


def test_ppoly():
    c = numpy.arange(36).reshape(2, 3, 3, 2)
    x = [-3, -1, 0, 1]
    poly = interpolate.PPoly(c, x, axis=1)
    oracle = reference.PPoly(c, x, axis=1)
    points = [-4, -3, -1.5, -1, 0, 1, 2]
    check(poly(points), oracle(points))
    check(poly.derivative()(points), oracle.derivative()(points))
    check(poly.integrate(-3, 0), oracle.integrate(-3, 0))


@pytest.mark.parametrize("x", [[0], [0, 2, 1], [0, 1, 1], [0, 1, numpy.inf]])
def test_invalid_knots(x):
    with pytest.raises(ValueError):
        interpolate.PchipInterpolator(x, x)


@pytest.mark.parametrize(
    "kind",
    [
        "linear",
        "nearest",
        "nearest-up",
        "zero",
        "slinear",
        "previous",
        "next",
        "cubic",
    ],
)
@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("fill", ["extrapolate", (-11.0, 12.0), numpy.nan])
def test_interp1d(kind, axis, fill):
    x = [0, 4, 2, 1, 6]
    shape = [2, 3, 4]
    shape[axis] = len(x)
    y = numpy.random.default_rng(42).standard_normal(shape)
    f = interpolate.interp1d(
        x, y, kind, axis, bounds_error=False, fill_value=fill
    )
    oracle = reference.interp1d(
        x, y, kind, axis, bounds_error=False, fill_value=fill
    )
    for points in (-1, 3, 6, [[0, 0.5, 1.5], [1.7, 5, 7]]):
        check(f(points), oracle(points))


@pytest.mark.parametrize("kind", ["linear", "nearest", "nearest-up", "next"])
def test_interp1d_strided_samples(kind):
    y = np.arange(60, dtype="float64").reshape(3, 5, 4)[::-1, ::-1, 1::2]
    x = list(range(5))
    f = interpolate.interp1d(
        x, y, kind=kind, axis=1, copy=False, fill_value="extrapolate"
    )
    points = [-1, 0, 0.5, 2.5, 4, 5]
    for value in (0, 17):
        y[1, 0, 0] = value
        oracle = reference.interp1d(
            x,
            numpy.array(y.tolist()),
            kind=kind,
            axis=1,
            fill_value="extrapolate",
        )
        check(f(points), oracle(points))


def test_interp1d_extreme_endpoints():
    x = [-1e308, 1e308]
    f = interpolate.interp1d(x, x)
    assert f([*x, 0]).tolist() == [*x, 0.0]
    f = interpolate.interp1d([0, 1], [1e308, 1.0])
    assert f(1).item() == 1.0


@pytest.mark.parametrize(
    "kind", ["periodic", "mixed", "left", "right", "derivatives"]
)
@pytest.mark.parametrize("n", [2, 3, 4, 20])
@pytest.mark.parametrize("axis", [0, 1, -1])
def test_spline_endpoints(kind, n, axis):
    rng = numpy.random.default_rng(42)
    x = numpy.cumsum(rng.uniform(0.25, 1.5, n))
    y = rng.normal(size=(n, 2, 3))
    if kind == "periodic":
        y[-1] = y[0]
    y = numpy.moveaxis(y, 0, axis)
    conditions = {
        "periodic": "periodic",
        "mixed": ("natural", "clamped"),
        "left": ("not-a-knot", (1, rng.random((2, 3)))),
        "right": ((2, rng.random((2, 3))), "not-a-knot"),
        "derivatives": ((1, rng.random((2, 3))), (2, rng.random((2, 3)))),
    }
    opts = {"axis": axis, "bc_type": conditions[kind]}
    spline = interpolate.CubicSpline(x, y, **opts)
    expected = reference.CubicSpline(x, y, **opts)
    check(spline.c, expected.c)
    queries = numpy.linspace(x[0] - 1, x[-1] + 1, 31)
    for nu in range(3):
        check(spline(queries, nu), expected(queries, nu))
    check(spline.integrate(-1, 15), expected.integrate(-1, 15))


@pytest.mark.parametrize("method", ["akima", "makima"])
@pytest.mark.parametrize("n", [2, 3, 5, 20])
def test_akima(method, n):
    rng = numpy.random.default_rng(42)
    x = numpy.cumsum(rng.uniform(0.25, 1.5, n))
    y = rng.normal(size=(2, n, 3))
    y[0, :, 1] = 1.0
    a = interpolate.Akima1DInterpolator(x, y, axis=1, method=method)
    b = reference.Akima1DInterpolator(x, y, axis=1, method=method)
    q = numpy.linspace(x[0] - 0.5, x[-1] + 1.0, 51)
    check(a.c, b.c)
    check(a(q), b(q))
    check(a(q, 1, True), b(q, 1, True))


@pytest.mark.parametrize(
    "boundary",
    [
        "invalid",
        "periodic",
        ("periodic", "natural"),
        ((1, [1.0]), "clamped"),
        ((3, 1.0), "clamped"),
    ],
)
def test_invalid_boundaries(boundary):
    with pytest.raises(ValueError):
        interpolate.CubicSpline([0, 1, 2], [0, 2, 1], bc_type=boundary)


@pytest.mark.parametrize(
    "kind",
    [
        "linear",
        "nearest",
        "nearest-up",
        "previous",
        "next",
        "zero",
        "slinear",
        "cubic",
    ],
)
@pytest.mark.parametrize("dtype", ["float32", "complex64", "complex128"])
def test_sorted_samples_and_fill(kind, dtype):
    x = [0.0, 2.0, 1.0, 3.0, 5.0]
    y = numpy.arange(30).reshape(2, 5, 3).astype(dtype)
    if dtype.startswith("complex"):
        y += 1j * y
    fill = (numpy.array([1.0, 2.0, 3.0]), numpy.array([[4.0], [5.0]]))
    opts = {"axis": 1, "kind": kind, "bounds_error": False, "fill_value": fill}
    a = interpolate.interp1d(x, y, **opts)
    b = reference.interp1d(x, y, **opts)
    points = numpy.array([[-1.0, 0.5], [1.0, 2.0], [4.25, 8.0]])
    check(a(points), b(points))
    assert a(points).dtype == str(b(points).dtype)
    a.fill_value = b.fill_value = ([1, 0, 2], -4)
    check(a(points), b(points))


@pytest.mark.parametrize("kind", ["CubicSpline", "CubicHermiteSpline"])
def test_complex_splines(kind):
    x = numpy.linspace(0, 2 * numpy.pi, 12)
    y = numpy.array([numpy.exp(1j * x), numpy.exp(2j * x)])
    args = [x, y]
    if kind == "CubicHermiteSpline":
        args.append(numpy.array([1j * y[0], 2j * y[1]]))
    a = getattr(interpolate, kind)(*args, axis=1)
    b = getattr(reference, kind)(*args, axis=1)
    q = numpy.linspace(-1, 7, 100)
    check(a(q), b(q))
    check(a.c, b.c)
    check(a.derivative(2)(q), b.derivative(2)(q))
    check(a.antiderivative()(q), b.antiderivative()(q))
    check(a.integrate(0, 1.5), b.integrate(0, 1.5))


def test_complex_derivative():
    x, y = [0.0, 1.0, 2.0, 3.0], [1.0, 2.0, 0.0, 4.0]
    bc = ((1, 2j), "natural")
    a = interpolate.CubicSpline(x, y, bc_type=bc)
    b = reference.CubicSpline(x, y, bc_type=bc)
    check(a.c, b.c)
    check(a.integrate(0.1, 2.4), b.integrate(0.1, 2.4))


@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("complex_values", [False, True])
def test_barycentric(axis, complex_values):
    x = numpy.cos(numpy.pi * numpy.arange(6) / 5)
    y = numpy.random.default_rng(42).normal(size=(6, 2, 3))
    if complex_values:
        y = y + 1j * y[::-1]
    y = numpy.moveaxis(y, 0, axis)
    a = interpolate.BarycentricInterpolator(x, y, axis, rng=42)
    b = reference.BarycentricInterpolator(x, y, axis, rng=42)
    check(a.wi, b.wi)
    check(a.yi, b.yi)
    for points in (0.0, x, [[0.0, 0.1], [-1.0, 1.0]]):
        check(a(points), b(points))
        check(a.derivative(points), b.derivative(points))
        check(a.derivatives(points, 3), b.derivatives(points, 3))
        check(a.derivative(points, 8), b.derivative(points, 8))
        check(
            interpolate.barycentric_interpolate(
                x, y, points, axis, der=[2, 0]
            ),
            reference.barycentric_interpolate(x, y, points, axis, der=[2, 0]),
        )


def test_reuse_interpolation_weights():
    xi = [-1.0, 0.0, 1.0]
    a = interpolate.BarycentricInterpolator(xi)
    a.set_yi([1.0, 0.0, 1.0])
    b = reference.BarycentricInterpolator(xi, [1.0, 0.0, 1.0])
    check(a.derivatives(0.5), b.derivatives(0.5))
    a.set_yi([1.0, 2.0, 3.0])
    b.set_yi([1.0, 2.0, 3.0])
    check(a.derivatives(xi, 5), b.derivatives(xi, 5))
    c = interpolate.BarycentricInterpolator(xi, [1.0, 2.0, 3.0], wi=a.wi)
    check(c([0.1, 0.2]), b([0.1, 0.2]))
    with pytest.raises(ValueError):
        c.set_yi([3.0, 4.0])
    check(c([0.1, 0.2]), b([0.1, 0.2]))
    with pytest.raises(ValueError):
        interpolate.BarycentricInterpolator([0.0, 0.0])
