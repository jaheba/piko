"""Check Fourier transforms, frequency conventions and shifts against SciPy."""

import numpy
import pytest
from piko.science import fft
from scipy import fft as reference

from piko import np


@pytest.mark.parametrize("name", ["dct", "dst", "idct", "idst"])
@pytest.mark.parametrize("kind", [1, 2, 3, 4])
@pytest.mark.parametrize("norm", ["backward", "forward", "ortho"])
@pytest.mark.parametrize("orthogonalize", [None, False, True])
def test_trig(name, kind, norm, orthogonalize):
    rng = numpy.random.default_rng(42)
    x = rng.normal(size=31)
    for n in (1, 2, 3, 4, 5, 8, 11, 16, 31, 45):
        if n == 1 and kind == 1 and "dct" in name:
            continue
        kw = {
            "type": kind,
            "n": n,
            "norm": norm,
            "orthogonalize": orthogonalize,
        }
        check(getattr(fft, name)(x, **kw), getattr(reference, name)(x, **kw))


@pytest.mark.parametrize("name", ["dctn", "idctn", "dstn", "idstn"])
@pytest.mark.parametrize("kind", [1, 2, 3, 4])
@pytest.mark.parametrize(
    "dtype", ["float32", "complex64", "complex128", "int64"]
)
def test_nd_trig(name, kind, dtype):
    rng = numpy.random.default_rng(42)
    x = rng.integers(-10, 10, size=(4, 3, 8)).astype(dtype)
    if dtype.startswith("complex"):
        x += 1j * rng.normal(size=x.shape)
    a = np.asarray(x.tolist(), dtype=dtype)
    kw = {"type": kind, "s": (5, 7), "axes": (-1, 0), "norm": "ortho"}
    check(
        getattr(fft, name)(a[:, ::-1, :], **kw),
        getattr(reference, name)(x[:, ::-1, :], **kw),
    )


@pytest.mark.parametrize("n", [4, 23, 60])
@pytest.mark.parametrize("name", ["fft", "ifft", "rfft", "irfft"])
def test_extreme_normalization(n, name):
    size = n // 2 + 1 if name == "irfft" else n
    values = numpy.linspace(0.5, 1, size)
    norm = "backward" if name.startswith("i") else "forward"
    expected = getattr(reference, name)(values, n=n, norm=norm)
    for scale in (1e308, 1e-310):
        result = getattr(fft, name)(values * scale, n=n, norm=norm)
        # Scale components separately to avoid overflowing a complex reciprocal.
        data = numpy.array(result.tolist())
        numpy.testing.assert_allclose(
            data.real / scale, expected.real, atol=1e-12
        )
        numpy.testing.assert_allclose(
            data.imag / scale, expected.imag, atol=1e-12
        )


def test_trig_errors():
    with pytest.raises(ValueError):
        fft.dct([1], type=1)
    with pytest.raises(ValueError):
        fft.dst([1], type=0)
    with pytest.raises(ValueError):
        fft.dctn([[1, 2]], axes=(0, 0))
    with pytest.raises(NotImplementedError):
        fft.dct([1], workers=2)


def check(actual, expected):
    assert actual.shape == expected.shape
    assert str(actual.dtype) == str(expected.dtype)
    tol = 3e-5 if expected.dtype in ("complex64", "float32") else 2e-12
    numpy.testing.assert_allclose(
        actual.tolist(), expected, rtol=tol, atol=tol
    )


@pytest.mark.parametrize(
    "n",
    [
        1,
        2,
        3,
        4,
        5,
        7,
        9,
        10,
        11,
        15,
        32,
        55,
        64,
        100,
        257,
        511,
        512,
        1009,
        1024,
    ],
)
@pytest.mark.parametrize("name", ["fft", "rfft", "ifft", "irfft"])
def test_lengths(n, name):
    rng = numpy.random.default_rng(n)
    x = rng.normal(size=n)
    if name != "rfft":
        x = x + 1j * rng.normal(size=n)
    check(
        getattr(fft, name)(np.asarray(x), n=n),
        getattr(reference, name)(x, n=n),
    )


@pytest.mark.parametrize("name", ["fft", "rfft", "ifft", "irfft"])
@pytest.mark.parametrize("norm", ["backward", "forward", "ortho"])
@pytest.mark.parametrize("dtype", ["float32", "float64", "int64"])
def test_strided(name, norm, dtype):
    x = numpy.random.default_rng(42).integers(-4, 5, (2, 10, 4)).astype(dtype)
    a = np.asarray(x.tolist(), dtype=dtype)
    for n in (3, 10, 15):
        check(
            getattr(fft, name)(a[:, ::-1, :], n, 1, norm),
            getattr(reference, name)(x[:, ::-1, :], n, 1, norm),
        )


@pytest.mark.parametrize(
    "name",
    ["fftn", "ifftn", "rfftn", "irfftn", "fft2", "ifft2", "rfft2", "irfft2"],
)
@pytest.mark.parametrize("axes", [None, (2, 0), (-2, -1)])
def test_multidimensional(name, axes):
    x = numpy.random.default_rng(42).normal(size=(5, 6, 7))
    if name.startswith("i"):
        x = x + 1j * numpy.random.default_rng(43).normal(size=x.shape)
    s = None if axes is None else (4, 9)
    check(
        getattr(fft, name)(np.asarray(x), s=s, axes=axes, norm="ortho"),
        getattr(reference, name)(x, s=s, axes=axes, norm="ortho"),
    )


@pytest.mark.parametrize("n", [1, 2, 5, 10, 11, 32])
def test_frequencies(n):
    check(fft.fftfreq(n, 0.2), reference.fftfreq(n, 0.2))
    check(fft.rfftfreq(n, 0.2), reference.rfftfreq(n, 0.2))
    data = numpy.arange(3 * n).reshape(3, n)
    for axes in (None, 0, -1, (0, 1)):
        shifted = fft.fftshift(data, axes)
        check(shifted, reference.fftshift(data, axes))
        check(fft.ifftshift(shifted, axes), data)


def test_errors():
    with pytest.raises(ValueError):
        fft.fft([])
    with pytest.raises(ValueError):
        fft.fft([1], norm="inverse")
    with pytest.raises(TypeError):
        fft.rfft([1j])
    with pytest.raises(ValueError):
        fft.fftn([[1]], axes=(0, 0))
    with pytest.raises(NotImplementedError):
        fft.fft([1], workers=2)


@pytest.mark.parametrize(
    "name", ["hfft", "ihfft", "hfft2", "ihfft2", "hfftn", "ihfftn"]
)
@pytest.mark.parametrize("norm", ["backward", "forward", "ortho"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_hermitian(name, norm, dtype):
    rng = numpy.random.default_rng(42)
    a = rng.normal(size=(5, 3, 7)).astype(dtype)
    if name.startswith("h"):
        a = a + 1j * rng.normal(size=a.shape).astype(dtype)
    for size in (None, 5, 8, 11, 12):
        if name.endswith("fft"):
            kw = {"n": size, "axis": 0}
        else:
            kw = {"s": None if size is None else (4, size), "axes": (2, 0)}
        check(
            getattr(fft, name)(a, norm=norm, **kw),
            getattr(reference, name)(a, norm=norm, **kw),
        )


@pytest.mark.parametrize("real", [True, False])
@pytest.mark.parametrize("name", ["next_fast_len", "prev_fast_len"])
def test_smooth_lengths(real, name):
    f = getattr(fft, name)
    ref = getattr(reference, name)
    for target in [*range(260), 93059, 1000000, 1048577, 10**10, 2**40 + 7]:
        assert f(target, real) == ref(target, real)
    with pytest.raises(ValueError):
        f(-1, real)


@pytest.mark.parametrize(
    "n", [3, 5, 7, 11, 13, 17, 19, 45, 121, 125, 441, 1000, 1001, 1980, 4095]
)
def test_mixed_radices(n):
    rng = numpy.random.default_rng(42)
    x = rng.normal(size=n)
    for values in (x, x + 1j * rng.normal(size=n)):
        check(fft.fft(values), reference.fft(values))
        check(fft.ifft(values), reference.ifft(values))
