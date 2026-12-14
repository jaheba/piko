"""Array convolution, image borders and overlap-add against SciPy."""

import numpy as np
import pytest
from piko.science import signal
from scipy import signal as ref

from piko import np as p


def check(a, b):
    assert a.shape == b.shape
    assert a.dtype.name == b.dtype.name
    tol = 3.0e-5 if b.dtype in (np.float32, np.complex64) else 5.0e-11
    np.testing.assert_allclose(a.tolist(), b, atol=tol, rtol=tol)


@pytest.mark.parametrize("convolve", [signal.fftconvolve, signal.oaconvolve])
@pytest.mark.parametrize("mode", ["full", "same", "valid"])
@pytest.mark.parametrize("phase", [1.0, 1j])
def test_extreme_convolution(convolve, mode, phase):
    x = np.linspace(0.5, 1.0, 1024) * phase
    y = np.linspace(1.0, 0.5, 9)
    expected = ref.convolve(x, y, mode=mode, method="direct")
    check(convolve(x * 1e308, y * 1e-308, mode=mode), expected)
    a = np.stack([x * 1e308, x * 1e-308])
    b = np.stack([y * 1e-308, y * 1e308])
    check(convolve(a, b, mode=mode, axes=(1,)), np.stack([expected, expected]))


def make(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    x = rng.integers(-15, 15, shape).astype(dtype)
    if x.dtype.kind == "c":
        x += 1j * rng.normal(size=shape)
    if x.dtype.kind == "f":
        x += rng.random(shape)
    return x


@pytest.mark.parametrize(
    "a,b",
    [
        ((2, 3), (3, 4)),
        ((4, 5), (2, 2)),
        ((4, 2), (5, 5)),
        ((3, 4, 5), (2, 3, 1)),
        ((1, 2, 3, 2), (2, 3, 4, 3)),
        ((3, 1), (3, 1)),
    ],
)
@pytest.mark.parametrize(
    "dtype", ["int16", "float32", "float64", "complex128"]
)
@pytest.mark.parametrize("mode", ["same", "valid", "full"])
def test_nd(a, b, dtype, mode):
    x = make(a, dtype, 42)
    y = make(b, dtype, 123)
    u = p.asarray(x)[:, ::-1]
    v = p.asarray(y)
    x = x[:, ::-1]
    for name in ("convolve", "correlate"):
        expected = getattr(ref, name)(x, y, mode, method="direct")
        for method in ("direct", "fft", "auto"):
            check(getattr(signal, name)(u, v, mode, method), expected)
    assert signal.choose_conv_method(u, v, mode) in ("direct", "fft")


@pytest.mark.parametrize(
    "a,b",
    [((1, 1), (2, 4)), ((3, 4), (2, 3)), ((2, 2), (7, 8)), ((1, 3), (1, 3))],
)
@pytest.mark.parametrize("boundary", ["fill", "symm", "wrap"])
@pytest.mark.parametrize("mode", ["same", "valid", "full"])
@pytest.mark.parametrize("dtype", ["int16", "float64", "complex128"])
def test_image(a, b, boundary, mode, dtype):
    x = make(a, dtype, 42)
    y = make(b, dtype, 123)
    for name in ("convolve2d", "correlate2d"):
        expected = getattr(ref, name)(x, y, mode, boundary, 3)
        check(
            getattr(signal, name)(
                p.asarray(x), p.asarray(y), mode, boundary, 3
            ),
            expected,
        )


@pytest.mark.parametrize(
    "a,b,axes",
    [
        ((3,), (4097,), None),
        ((16384,), (95,), -1),
        ((1,), (2,), 0),
        ((4, 1024), (1, 7), 1),
        ((3, 1, 7), (1, 512, 13), [2]),
        ((1, 512, 3), (2, 5, 1), [1, -1]),
        ((3, 2048), (2, 7), None),
        ((1024, 6), (9, 3), [1, 0]),
        ((2, 3, 1), (1, 3, 4), [0, 2]),
    ],
)
@pytest.mark.parametrize("mode", ["same", "full", "valid"])
@pytest.mark.parametrize("dtype", ["float64", "int16", "complex64"])
def test_fft(a, b, axes, mode, dtype):
    x = make(a, dtype, 42)
    y = make(b, dtype, 123)
    expected = ref.fftconvolve(x, y, mode, axes)
    if dtype == "complex64":
        # Separate single-precision FFT roundoff from alignment errors
        # on samples whose positive and negative terms nearly cancel.
        precise = ref.fftconvolve(
            x.astype("complex128"), y.astype("complex128"), mode, axes
        )
        expected = precise.astype(expected.dtype)
    for f in (signal.oaconvolve, signal.fftconvolve):
        check(f(p.asarray(x), p.asarray(y), mode, axes), expected)


def test_validation():
    for f in (
        signal.convolve,
        signal.correlate,
        signal.convolve2d,
        signal.correlate2d,
        signal.fftconvolve,
        signal.oaconvolve,
    ):
        with pytest.raises(ValueError):
            f(p.ones((2, 3)), p.ones((3, 2)), "valid")
        with pytest.raises(ValueError):
            f(p.ones((2, 3)), p.ones(2))
    for f in (signal.fftconvolve, signal.oaconvolve):
        assert f(p.ones((3, 0)), p.ones((2, 3))).shape == (0,)
        for axes in [(0, 0), [], 1]:
            with pytest.raises(ValueError):
                f(p.ones((3, 3)), p.ones((2, 2)), axes=axes)
    with pytest.raises(ValueError):
        signal.convolve2d([[1]], [[2]], boundary="bad")
