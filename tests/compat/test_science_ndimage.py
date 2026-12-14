"""Boundary conventions and separable filtering against SciPy."""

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


def compare(actual, expected):
    assert isinstance(actual, np.ndarray)
    assert actual.shape == expected.shape
    assert actual.dtype == str(expected.dtype)
    tol = 2e-6 if actual.dtype in ("float32", "complex64") else 1e-12
    numpy.testing.assert_allclose(
        actual.tolist(), expected, rtol=tol, atol=tol
    )


@pytest.mark.parametrize(
    "name", ["uniform_filter1d", "minimum_filter1d", "maximum_filter1d"]
)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("size", [1, 2, 7, 32])
def test_moving(name, mode, size):
    data = numpy.random.default_rng(42).normal(size=(2, 5, 3))
    values = np.array(data.tolist())[:, ::-1]
    for origin in {0, -(size // 2), (size - 1) // 2}:
        kwargs = {"axis": 1, "mode": mode, "cval": 0.5, "origin": origin}
        compare(
            getattr(ndimage, name)(values, size, **kwargs),
            getattr(reference, name)(data[:, ::-1], size, **kwargs),
        )


@pytest.mark.parametrize(
    "name",
    ["uniform_filter", "minimum_filter", "maximum_filter", "gaussian_filter"],
)
@pytest.mark.parametrize(
    "dtype", ["uint8", "int32", "float32", "float64", "bool"]
)
def test_separable(name, dtype):
    values = (
        numpy.random.default_rng(42)
        .integers(0, 40, size=(7, 5, 4))
        .astype(dtype)
    )
    kwargs = {"axes": (2, 0), "mode": ("reflect", "constant"), "cval": 2}
    if name == "gaussian_filter":
        kwargs.update(sigma=(1.5, 0.8), radius=(3, 5))
    else:
        kwargs.update(size=(4, 3), origin=(-1, 1))
    compare(
        getattr(ndimage, name)(
            np.array(values.tolist(), dtype=dtype), **kwargs
        ),
        getattr(reference, name)(values, **kwargs),
    )


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("order", [0, 1, 2, 3, 4, 5])
def test_gaussian_derivatives(mode, order):
    data = numpy.random.default_rng(23).normal(size=(3, 11))
    kwargs = {"mode": mode, "order": order, "cval": 2, "truncate": 3.5}
    compare(
        ndimage.gaussian_filter1d(data.tolist(), 1.2, **kwargs),
        reference.gaussian_filter1d(data, 1.2, **kwargs),
    )


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "weights",
    [[1.0, 2.0, 3.0], [1j, 1.0 - 2j, 3 + 1j, -2.0], [1.0, 2.0, 3.0, 4.0]],
)
@pytest.mark.parametrize("name", ["convolve1d", "correlate1d"])
def test_complex(mode, weights, name):
    rng = numpy.random.default_rng(534)
    data = rng.normal(size=(5, 3)) + 1j * rng.normal(size=(5, 3))
    kwargs = {"axis": 0, "mode": mode, "origin": -1, "cval": 2 + 1j}
    compare(
        getattr(ndimage, name)(data.tolist(), weights, **kwargs),
        getattr(reference, name)(data, weights, **kwargs),
    )


def test_output():
    a = np.arange(60).reshape(5, 12)
    out = a[::-1, ::2]
    expected = reference.uniform_filter(
        numpy.arange(60).reshape(5, 12)[:, ::2], (2, 3)
    )
    assert ndimage.uniform_filter(a[:, ::2], (2, 3), output=out) is out
    compare(out, expected)
    compare(
        ndimage.gaussian_filter([1, 0, 1], 1, output=np.float32),
        reference.gaussian_filter([1, 0, 1], 1, output=numpy.float32),
    )
    compare(
        ndimage.uniform_filter([[1, 2], [3, 4]], 2, output="float64"),
        reference.uniform_filter([[1, 2], [3, 4]], 2, output="float64"),
    )


@pytest.mark.parametrize("sigma", [0.51, 1.25, 2.5, 3.75, 4.0, 9.0, 20.0])
def test_integer_smoothing(sigma):
    x = numpy.arange(256, dtype="uint8")
    a = np.array(x.tolist(), dtype="uint8")
    expected = reference.gaussian_filter1d(x, sigma)
    actual = ndimage.gaussian_filter1d(a, sigma)
    # Different libm implementations can tip exact ramp values just
    # below a truncation boundary. The discrepancy is at most one unit.
    numpy.testing.assert_allclose(actual.tolist(), expected, atol=1)
    compare(
        ndimage.gaussian_filter1d(a, sigma, output=float),
        reference.gaussian_filter1d(x, sigma, output=float),
    )


def test_oversized_windows():
    # A full period of wrap padding always contains all three samples.
    values = [1.0, 2.0, 6.0]
    size = 300_000_000
    assert (
        ndimage.uniform_filter1d(values, size, mode="wrap").tolist()
        == [3.0] * 3
    )
    assert (
        ndimage.maximum_filter1d(values, size, mode="mirror").tolist()
        == [6.0] * 3
    )
    assert (
        ndimage.minimum_filter1d(values, size, mode="constant").tolist()
        == [0.0] * 3
    )


def test_empty_and_singleton():
    assert ndimage.gaussian_filter(np.empty((0, 3)), 1).shape == (0, 3)
    for mode in MODES:
        compare(
            ndimage.uniform_filter1d([3.0], 91, mode=mode),
            reference.uniform_filter1d([3.0], 91, mode=mode),
        )


def test_invalid_arguments():
    with pytest.raises(ValueError):
        ndimage.maximum_filter1d([1, 2], 2, origin=1)
    with pytest.raises(RuntimeError):
        ndimage.uniform_filter1d([1, 2], 0)
    with pytest.raises(RuntimeError):
        ndimage.gaussian_filter([1, 2], (1, 2))
    with pytest.raises(RuntimeError):
        ndimage.convolve1d([1, 2], [1, 1], mode="invalid")
    with pytest.raises(RuntimeError):
        ndimage.convolve1d([1, 2], [1, 1], output=np.zeros(4))


@pytest.mark.parametrize("name", ["convolve", "correlate"])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("axes", [(0, 2), (2, 0), (1, 2)])
def test_kernel(name, mode, axes):
    rng = numpy.random.default_rng(42)
    a = rng.normal(size=(3, 4, 5))
    w = rng.normal(size=(3, 2))
    w[1, 0] = 0.0
    opts = {"origin": (0, 0), "axes": axes, "cval": 0.5, "mode": mode}
    compare(
        getattr(ndimage, name)(
            np.array(a.tolist())[::-1, :, ::-1], w.tolist(), **opts
        ),
        getattr(reference, name)(a[::-1, :, ::-1], w, **opts),
    )


@pytest.mark.parametrize("name", ["convolve", "correlate"])
@pytest.mark.parametrize("origin", [(-1, 1), (0, -1), (0, 0)])
def test_complex_kernel(name, origin):
    rng = numpy.random.default_rng(42)
    a = rng.normal(size=(4, 6))
    w = rng.normal(size=(2, 3)) + 1j * rng.normal(size=(2, 3))
    opts = {"origin": origin, "cval": 1, "mode": "constant"}
    compare(
        getattr(ndimage, name)(a.tolist(), w.tolist(), **opts),
        getattr(reference, name)(a, w, **opts),
    )


@pytest.mark.parametrize(
    "name,extra",
    [
        ("median_filter", {}),
        ("rank_filter", {"rank": 2}),
        ("rank_filter", {"rank": -1}),
        ("percentile_filter", {"percentile": -15.5}),
        ("percentile_filter", {"percentile": 100}),
        ("minimum_filter", {}),
        ("maximum_filter", {}),
    ],
)
@pytest.mark.parametrize(
    "mode", ["nearest", "mirror", "reflect", "wrap", "constant"]
)
@pytest.mark.parametrize("kind", ["line", "box", "mask"])
def test_rank(name, extra, mode, kind):
    data = numpy.random.default_rng(42).integers(-10, 10, size=(4, 6, 5))
    opts = {"mode": mode, "cval": 3, **extra}
    if kind == "box":
        opts.update(axes=(0, 2), size=(2, 3), origin=(-1, 1))
    elif kind == "mask":
        opts.update(axes=(1, 2), footprint=[[0, 1, 1], [1, 1, 0]])
    else:
        opts.update(axes=(1,), size=5, origin=1)
    compare(
        getattr(ndimage, name)(np.array(data.tolist())[:, ::-1], **opts),
        getattr(reference, name)(data[:, ::-1], **opts),
    )


def test_rank_validation():
    with pytest.raises(RuntimeError):
        ndimage.rank_filter([1, 2], 5, size=3)
    with pytest.raises(RuntimeError):
        ndimage.percentile_filter([1, 2], 101, size=3)
    with pytest.raises(ValueError):
        ndimage.median_filter([1, 2], footprint=[False, False])
    with pytest.raises(RuntimeError):
        ndimage.convolve([[1, 2]], [1, 2])
    with pytest.warns(UserWarning):
        ndimage.minimum_filter([1, 2], size=2, footprint=[1, 0, 1])


@pytest.mark.parametrize(
    "name",
    [
        "prewitt",
        "sobel",
        "laplace",
        "gaussian_laplace",
        "gaussian_gradient_magnitude",
    ],
)
@pytest.mark.parametrize(
    "dtype", ["float32", "float64", "complex128", "int32"]
)
@pytest.mark.parametrize("subset", [True, False])
def test_derivatives(name, dtype, subset):
    rng = numpy.random.default_rng(42)
    a = rng.normal(size=(4, 6, 5)) * 8
    if dtype.startswith("complex"):
        a = a + 1j * rng.normal(size=a.shape)
    a = a.astype(dtype)
    kwargs = {"cval": 0.5}
    if name in ("prewitt", "sobel"):
        kwargs.update(
            axis=1 if subset else -1, mode=("reflect", "constant", "mirror")
        )
    else:
        if subset:
            kwargs.update(axes=(0, 2), mode=("constant", "mirror"))
        if name.startswith("gaussian"):
            kwargs.update(sigma=1.1, truncate=3.0)
    compare(
        getattr(ndimage, name)(np.array(a.tolist(), dtype=dtype), **kwargs),
        getattr(reference, name)(a, **kwargs),
    )
