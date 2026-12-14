"""B-spline interpolation, coordinate sampling and geometric transforms."""

import numpy
import pytest
from piko.science import ndimage
from scipy import ndimage as reference

from piko import np

MODES = [
    "reflect",
    "mirror",
    "nearest",
    "constant",
    "wrap",
    "grid-wrap",
    "grid-constant",
    "grid-mirror",
]


def check(actual, expected):
    assert isinstance(actual, np.ndarray)
    assert actual.shape == expected.shape
    assert actual.dtype == str(expected.dtype)
    tol = 3e-6 if actual.dtype in ("float32", "complex64") else 1e-11
    numpy.testing.assert_allclose(
        actual.tolist(), expected, rtol=tol, atol=tol
    )


@pytest.mark.parametrize("order", [2, 3, 4, 5])
@pytest.mark.parametrize("mode", MODES)
def test_prefilter(order, mode):
    for n in (1, 2, 7, 65):
        values = numpy.random.default_rng(42).normal(size=(n, 4))
        x = np.array(values.tolist())[::-1]
        opts = {"mode": mode, "order": order}
        check(
            ndimage.spline_filter1d(x, axis=0, **opts),
            reference.spline_filter1d(values[::-1], axis=0, **opts),
        )
        check(
            ndimage.spline_filter(x, **opts),
            reference.spline_filter(values[::-1], **opts),
        )


@pytest.mark.parametrize("order", range(6))
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("prefilter", [False, True])
def test_shift(order, mode, prefilter):
    data = numpy.random.default_rng(42).normal(size=(9, 7))
    opts = {"mode": mode, "order": order, "cval": 0.45, "prefilter": prefilter}
    delta = (1.27, -0.83)
    check(
        ndimage.shift(data.tolist(), delta, **opts),
        reference.shift(data, delta, **opts),
    )


@pytest.mark.parametrize("order", range(6))
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("grid", [True, False])
def test_zoom(order, mode, grid):
    if grid and mode in ("constant", "wrap"):
        with pytest.warns(UserWarning):
            ndimage.zoom([0.0, 1.0], 2, mode=mode, grid_mode=True, order=order)
        return
    data = numpy.random.default_rng(42).normal(size=(8, 5))
    opts = {"mode": mode, "order": order, "cval": 0.45, "grid_mode": grid}
    size = (0.75, 1.8)
    check(
        ndimage.zoom(data.tolist(), size, **opts),
        reference.zoom(data, size, **opts),
    )


def test_zoom_empty_singleton():
    assert ndimage.zoom([1, 2, 3], 0).shape == (0,)
    assert ndimage.zoom(np.zeros((0, 2)), 2.0).shape == (0, 4)
    check(
        ndimage.zoom([1.0, 2.0, 3.0, 4.0], 0.25),
        reference.zoom([1.0, 2.0, 3.0, 4.0], 0.25),
    )
    with pytest.raises(RuntimeError):
        ndimage.zoom([1, 2, 3], 2, order=6)
    with pytest.raises(ValueError):
        ndimage.zoom([1, 2, 3], -1)


@pytest.mark.parametrize("order", range(6))
@pytest.mark.parametrize("mode", MODES)
def test_coordinates(order, mode):
    rng = numpy.random.default_rng(42)
    a = rng.normal(size=(6, 7))
    coords = rng.uniform(-12, 12, size=(2, 7, 5))
    opts = {"order": order, "mode": mode, "cval": 0.4}
    check(
        ndimage.map_coordinates(
            np.array(a.tolist())[::-1], coords.tolist(), **opts
        ),
        reference.map_coordinates(a[::-1], coords, **opts),
    )


@pytest.mark.parametrize("order", [0, 1, 3, 5])
@pytest.mark.parametrize(
    "matrix",
    [
        [1.25, 0.5],
        [[1.0, 0.4], [0.2, 0.75]],
        [[1.0, 0.4, -0.5], [0.2, 0.75, 0.1]],
        [[1.0, 0.4, -0.5], [0.2, 0.75, 0.1], [0.0, 0.0, 1.0]],
    ],
)
def test_affine(order, matrix):
    a = numpy.random.default_rng(32).normal(size=(7, 8))
    opts = {
        "output_shape": (5, 11),
        "offset": (0.1, -0.5),
        "order": order,
        "mode": "reflect",
    }
    check(
        ndimage.affine_transform(a.tolist(), matrix, **opts),
        reference.affine_transform(a, matrix, **opts),
    )


@pytest.mark.parametrize("angle", [0, 90, -90, 180, 31.7, -47.5])
@pytest.mark.parametrize("reshape", [True, False])
@pytest.mark.parametrize("axes", [(0, 1), (2, 0)])
def test_rotate(angle, reshape, axes):
    a = numpy.random.default_rng(42).normal(size=(3, 7, 5))
    opts = {"axes": axes, "reshape": reshape}
    check(
        ndimage.rotate(a.tolist(), angle, **opts),
        reference.rotate(a, angle, **opts),
    )


@pytest.mark.parametrize("mode", MODES)
def test_prefiltered(mode):
    rng = numpy.random.default_rng(473)
    a = rng.normal(size=(3, 4, 5))
    points = rng.uniform(-2, 6, size=(3, 22))
    opts = {"order": 3, "mode": mode, "prefilter": False}
    check(
        ndimage.map_coordinates(a.tolist(), points.tolist(), **opts),
        reference.map_coordinates(a, points, **opts),
    )


def test_integer_output():
    x = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 600.0]
    coords = [numpy.arange(0.5, 7.5).tolist()]
    for dtype in ("int8", "uint8", "float32"):
        check(
            ndimage.map_coordinates(x, coords, order=1, output=dtype),
            reference.map_coordinates(x, coords, order=1, output=dtype),
        )


def test_alias_and_complex():
    rng = numpy.random.default_rng(42)
    a = rng.normal(size=(5, 4)) + 1j * rng.normal(size=(5, 4))
    x = np.array(a.tolist())
    result = ndimage.rotate(x, 36, reshape=False, output=x)
    assert result is x
    check(result, reference.rotate(a, 36, reshape=False))
    check(
        ndimage.zoom(x, 1.3, mode="grid-constant", cval=1j),
        reference.zoom(
            numpy.array(x.tolist()), 1.3, mode="grid-constant", cval=1j
        ),
    )


def test_invalid_coordinate_arrays():
    with pytest.raises(RuntimeError):
        ndimage.map_coordinates([0, 1], [0, 1])
    with pytest.raises(ValueError):
        ndimage.rotate([1, 2], 20)
    with pytest.raises(ValueError):
        ndimage.affine_transform([[1, 2]], [[1, 0, 0], [0, 1, 0], [0, 1, 1]])


@pytest.mark.parametrize("angle", [30, 45, 60, 120])
def test_half_pixel_rotation(angle):
    a = numpy.arange(13 * 8, dtype=float).reshape(13, 8)
    actual = ndimage.rotate(a.tolist(), angle, order=0, cval=-1)
    expected = reference.rotate(a, angle, order=0, cval=-1)
    assert actual.shape == expected.shape
    assert actual.dtype == str(expected.dtype)
    values = numpy.asarray(actual.tolist())
    # Fused and separate multiply-adds can round a half-pixel either way.
    # At every disagreement both answers must be nearest source pixels.
    radians = numpy.deg2rad(angle)
    c, s = numpy.cos(radians), numpy.sin(radians)
    center = (numpy.array(a.shape) - 1) / 2
    out_center = (numpy.array(expected.shape) - 1) / 2
    for index in numpy.argwhere(values != expected):
        point = center + numpy.array([[c, s], [-s, c]]) @ (index - out_center)
        for pixel in (values[tuple(index)], expected[tuple(index)]):
            assert 0 <= pixel < a.size and pixel.is_integer()
            row, col = divmod(int(pixel), a.shape[1])
            assert numpy.all(numpy.abs(point - [row, col]) <= 0.5 + 1e-14)


def test_short_axes_do_not_require_full_padding():
    # A full 12-cell border in eight dimensions would exceed 200 billion cells.
    x = np.arange(256, dtype=float).reshape((2,) * 8)
    coords = [[0.0, 1.0]] * 8
    values = ndimage.map_coordinates(x, coords, mode="nearest")
    numpy.testing.assert_allclose(values.tolist(), [0.0, 255.0], atol=1e-12)


def test_quarter_turn_does_not_alias_input():
    data = np.arange(12).reshape(3, 4)
    turned = ndimage.rotate(data, 90)
    assert turned.tolist() == [[3, 7, 11], [2, 6, 10], [1, 5, 9], [0, 4, 8]]
    turned[0, 0] = 99
    assert data[0, 3] == 3
