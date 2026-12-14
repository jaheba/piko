"""Check window conventions and frequency-domain estimates against SciPy."""

import numpy
import pytest
from piko.science import signal
from scipy import signal as reference

from piko import np


def check(actual, expected):
    assert actual.shape == expected.shape
    assert str(actual.dtype) == str(expected.dtype)
    tol = 3e-5 if expected.dtype in ("float32", "complex64") else 3e-12
    numpy.testing.assert_allclose(
        actual.tolist(), expected, rtol=tol, atol=tol
    )


@pytest.mark.parametrize(
    "window",
    [
        "boxcar",
        "hann",
        "hann_periodic",
        "hann_symmetric",
        "hamming",
        "blackman",
        "blackmanharris",
        "nuttall",
        "flattop",
        "triang",
        "bartlett",
        "cosine",
        ("kaiser", 8.0),
        ("gaussian", 3.0),
        ("tukey", 0.35),
        5.0,
    ],
)
@pytest.mark.parametrize("periodic", [True, False])
def test_windows(window, periodic):
    with pytest.raises(ValueError):
        signal.get_window(window, 0, periodic)
    for n in (1, 2, 3, 7, 8, 31, 32):
        check(
            signal.get_window(window, n, periodic),
            reference.get_window(window, n, periodic),
        )


@pytest.mark.parametrize("name", ["welch", "csd", "coherence", "periodogram"])
@pytest.mark.parametrize("nfft", [31, 32, 64])
@pytest.mark.parametrize("trend", ["constant", "linear", False])
@pytest.mark.parametrize("dtype", ["float64", "float32", "complex128"])
def test_spectra(name, nfft, trend, dtype):
    rng = numpy.random.default_rng(42)
    x, y = rng.normal(size=(2, 3, 93, 2)).astype(dtype)
    if dtype == "complex128":
        x += 1j * rng.normal(size=x.shape)
        y += 1j * rng.normal(size=y.shape)
    args = (x, y) if name in ("csd", "coherence") else (x,)
    options = {"axis": 1, "detrend": trend, "fs": 31.0, "nfft": nfft}
    if name != "periodogram":
        options.update(nperseg=25, noverlap=9)
    if name != "coherence":
        options.update(return_onesided=dtype != "complex128")
    actual = getattr(signal, name)(
        *(np.array(v.tolist(), dtype=dtype) for v in args), **options
    )
    expected = getattr(reference, name)(*args, **options)
    for result, target in zip(actual, expected, strict=True):
        check(result, target)


@pytest.mark.parametrize("name", ["welch", "csd"])
@pytest.mark.parametrize("window", ["hann", "hamming", ("tukey", 0.5)])
def test_median_spectrum(name, window):
    x, y = numpy.random.default_rng(42).normal(size=(2, 110))
    args = (x, y) if name == "csd" else (x,)
    options = {
        "window": window,
        "nperseg": 21,
        "scaling": "spectrum",
        "average": "median",
        "return_onesided": False,
    }
    result = getattr(signal, name)(*args, **options)
    expected = getattr(reference, name)(*args, **options)
    for a, b in zip(result, expected, strict=True):
        check(a, b)


@pytest.mark.parametrize("n", [1, 4, 5, 11, 16, 31, 32, 50])
def test_hilbert(n):
    x = numpy.random.default_rng(42).normal(size=(27, 2))
    check(signal.hilbert(x, N=n, axis=0), reference.hilbert(x, N=n, axis=0))
