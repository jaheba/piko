"""Interpolation on rectilinear grids and scattered point clouds."""

import numpy
import pytest
from piko.science import interpolate
from scipy import interpolate as reference

from piko import np


def check(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == str(expected.dtype)
    numpy.testing.assert_allclose(
        actual.tolist(),
        expected,
        rtol=3e-6 if actual.dtype in ("complex64", "float32") else 2e-13,
        atol=2e-13,
    )


@pytest.mark.parametrize("method", ["linear", "nearest"])
@pytest.mark.parametrize("fill", [None, -20.0, numpy.nan])
@pytest.mark.parametrize(
    "dtype", ["float64", "float32", "int64", "complex64", "complex128"]
)
@pytest.mark.parametrize("tail", [(), (2, 3)])
def test_grid(method, fill, dtype, tail):
    rng = numpy.random.default_rng(42)
    points = ([0.0, 1.0, 3.0, 5.0], [2.0, 1.0, 0.0], [1.0])
    values = rng.integers(-10, 10, size=(4, 3, 1, *tail)).astype(dtype)
    if dtype.startswith("complex"):
        values += 1j * rng.normal(size=values.shape)
    if dtype == "int64":
        # SciPy 1.18 retains the integer dtype on descending grids,
        # then fails when assigning NaN, even for an empty mask.
        points = (points[0], points[1][::-1], points[2])
    args = {"bounds_error": False, "fill_value": fill}
    actual = interpolate.RegularGridInterpolator(points, values, **args)
    expected = reference.RegularGridInterpolator(points, values, **args)
    xi = rng.uniform(-1, 4, (3, 6, 3))
    xi[:, :, 2] = 1.0
    xi[1, 2, 2] = 2.0
    xi[0, 2, 1] = numpy.nan
    check(actual(xi, method), expected(xi, method))
    check(
        interpolate.interpn(points, values, xi, method, **args),
        reference.interpn(points, values, xi, method, **args),
    )


@pytest.mark.parametrize("method", ["linear", "nearest"])
def test_query_forms(method):
    grid = ([0, 2, 4], [1, 1.5, 2])
    z = numpy.arange(9).reshape(3, 3)
    actual = interpolate.RegularGridInterpolator(grid, z, method)
    expected = reference.RegularGridInterpolator(grid, z, method)
    for x in (
        [1.0, 1.25],
        (1.0, 1.25),
        ([[0.0], [1.0], [2.0]], [1.0, 1.5]),
        [[4.0, 2.0], [0.0, 1.0]],
    ):
        check(actual(x), expected(x))
    x = numpy.linspace(0, 2, 9)
    check(
        interpolate.interpn(([0, 1, 2],), [1, 4, 0], x, method),
        reference.interpn(([0, 1, 2],), [1, 4, 0], x, method),
    )


@pytest.mark.parametrize("rescale", [True, False])
@pytest.mark.parametrize(
    "dtype", ["float32", "float64", "complex64", "complex128"]
)
def test_scattered(rescale, dtype):
    rng = numpy.random.default_rng(42)
    x = rng.random((64, 3)) * [1.0, 2.0, 100.0]
    y = rng.random((64, 2)).astype(dtype)
    if dtype.startswith("complex"):
        y += 1j * rng.random(y.shape)
    a = interpolate.NearestNDInterpolator(
        tuple(x.T), y, rescale, {"leafsize": 4}
    )
    b = reference.NearestNDInterpolator(x, y, rescale, {"leafsize": 4})
    for args in [
        (rng.normal(size=(2, 4, 3)),),
        ([1.0, 0.4, 10.0],),
        (1.0, 0.2, 3.0),
        ([[0.2], [0.8]], [0.1, 0.2, 0.4], 50.0),
    ]:
        check(a(*args), b(*args))
        check(
            a(*args, p=1, distance_upper_bound=0.25),
            b(*args, p=1, distance_upper_bound=0.25),
        )


def test_descending_integer_grid():
    grid = ([1, 0], [0, 2])
    values = numpy.array([[1, 2], [3, 4]])
    points = [[1, 0], [0, 1.9], [0, 3]]
    check(
        interpolate.interpn(grid, values, points, "nearest", False),
        reference.interpn(
            grid, values.astype(float), points, "nearest", False
        ),
    )


def test_grid_validation():
    for knots in ([0.0, 1.0, 1.0], [2.0, 3.0, 1.0], [0.0, numpy.inf, 3.0]):
        with pytest.raises(ValueError):
            interpolate.RegularGridInterpolator((knots,), [1, 2, 3])
    with pytest.raises(ValueError):
        interpolate.interpn(([0, 1],), [1, 2], [2.0])
    with pytest.raises(ValueError):
        interpolate.interpn(([0, 1],), [1, 2, 3], [1.0])
    with pytest.raises(ValueError):
        interpolate.NearestNDInterpolator(np.ones((3, 2)), [1, 2])
