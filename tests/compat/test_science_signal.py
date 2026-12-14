"""Check peak geometry, filtering and signal transforms against SciPy."""

import numpy
import pytest
from piko.science import signal
from scipy import signal as reference

from piko import np


def check_array(actual, expected):
    assert isinstance(actual, np.ndarray)
    assert str(actual.dtype) == str(expected.dtype)
    assert actual.shape == expected.shape
    numpy.testing.assert_allclose(
        actual.tolist(), expected, rtol=1e-12, atol=1e-12
    )


def check_peaks(values, **kwargs):
    indices, props = signal.find_peaks(values, **kwargs)
    expected, expected_props = reference.find_peaks(values, **kwargs)
    check_array(indices, expected)
    assert props.keys() == expected_props.keys()
    for key in props:
        check_array(props[key], expected_props[key])


@pytest.mark.parametrize("wlen", [None, 4, 8.5, 31])
@pytest.mark.parametrize("rel_height", [0.2, 0.5, 1.3])
def test_peak_properties(wlen, rel_height):
    rng = numpy.random.default_rng(42)
    for n in (0, 1, 2, 10, 101, 300):
        for x in (rng.normal(size=n), rng.integers(-5, 5, n)):
            all_values = (None, None)
            check_peaks(
                x.tolist(),
                height=all_values,
                threshold=all_values,
                plateau_size=all_values,
                prominence=all_values,
                width=all_values,
                wlen=wlen,
                rel_height=rel_height,
            )


def test_conditions():
    rng = numpy.random.default_rng(987)
    x = rng.normal(size=500)
    for distance in (1, 2.1, 7, 30):
        check_peaks(
            x,
            height=(numpy.sin(x), None),
            distance=distance,
            threshold=(0.1, 4),
            prominence=(0.5, 3),
            width=(0.3, 4.0),
        )
    check_peaks(
        [0, 5, 5, 0, 1, 2, 3, 3, 3, 0, 4, 0], plateau_size=(2, 3), width=1
    )
    check_peaks([0, 2, 0, 2, 0], distance=3)


def test_reuse_geometry():
    data = [1, 3, 2, 4, 2, 0, 3, 2, 3, 0]
    indices = [6, 3, 8, 1, 6]
    actual = signal.peak_prominences(data, indices)
    expected = reference.peak_prominences(data, indices)
    for col, target in zip(actual, expected, strict=True):
        check_array(col, target)
    widths = signal.peak_widths(data, indices, prominence_data=actual)
    for col, target in zip(
        widths, reference.peak_widths(data, indices), strict=True
    ):
        check_array(col, target)


def test_invalid_peaks():
    with pytest.raises(ValueError):
        signal.find_peaks([0, 2, 1], distance=0)
    with pytest.raises(ValueError):
        signal.find_peaks([0, 2, 1], width=1, wlen=1)
    with pytest.raises(ValueError):
        signal.peak_prominences([1, 2, 3], [3])
    with pytest.raises(ValueError):
        signal.peak_widths([0, 2, 1], [1], prominence_data=([2], [2], [2]))


@pytest.mark.parametrize(
    "mode", ["interp", "nearest", "mirror", "constant", "wrap"]
)
@pytest.mark.parametrize(
    "length,degree", [(1, 0), (4, 2), (5, 3), (8, 4), (13, 3)]
)
@pytest.mark.parametrize("deriv", [0, 1, 2])
def test_savgol(mode, length, degree, deriv):
    x = numpy.random.default_rng(42).standard_normal((2, 15, 3))
    options = {
        "mode": mode,
        "axis": 1,
        "deriv": deriv,
        "delta": 1.5,
        "cval": 2.3,
    }
    actual = signal.savgol_filter(np.asarray(x), length, degree, **options)
    expected = reference.savgol_filter(x, length, degree, **options)
    check_array(actual, expected)


@pytest.mark.parametrize("pos", [None, 0, 1.5, 4])
@pytest.mark.parametrize("use", ["dot", "conv"])
def test_coefficients(pos, use):
    for deriv in range(5):
        check_array(
            signal.savgol_coeffs(5, 3, deriv, pos=pos, use=use),
            reference.savgol_coeffs(5, 3, deriv, pos=pos, use=use),
        )


@pytest.mark.parametrize("axis", [0, -1])
@pytest.mark.parametrize("kind", ["linear", "constant"])
def test_detrend(axis, kind):
    x = numpy.random.default_rng(42).standard_normal((18, 20))
    bp = [9, 1, 2, 2]
    a = np.asarray(x)
    result = signal.detrend(a, axis, kind, bp, overwrite_data=True)
    check_array(result, reference.detrend(x, axis, kind, bp))
    if kind == "linear":
        check_array(a, reference.detrend(x, axis, kind, bp))


def test_long_window():
    for mode in ("wrap", "mirror", "nearest", "constant"):
        x = [2, 3, 7]
        check_array(
            signal.savgol_filter(x, 15, 3, mode=mode),
            reference.savgol_filter(x, 15, 3, mode=mode),
        )


@pytest.mark.parametrize("mode", ["full", "valid", "same"])
@pytest.mark.parametrize(
    "n,m", [(1, 1), (3, 4), (4, 3), (4, 6), (15, 15), (35, 18), (128, 256)]
)
@pytest.mark.parametrize("dtype", ["int64", "float64", "complex128"])
def test_convolution(n, m, mode, dtype):
    rng = numpy.random.default_rng(42)
    a = rng.integers(-10, 10, n).astype(dtype)
    b = rng.integers(-10, 10, m).astype(dtype)
    if dtype == "complex128":
        a += 1j * rng.normal(size=n)
        b += 1j * rng.normal(size=m)
    x, y = np.asarray(a), np.asarray(b)
    check_array(
        signal.correlation_lags(n, m, mode),
        reference.correlation_lags(n, m, mode),
    )
    check_array(
        signal.fftconvolve(x, y, mode), reference.fftconvolve(a, b, mode)
    )
    for op in ("convolve", "correlate"):
        expected = getattr(reference, op)(a, b, mode, method="direct")
        for method in ("direct", "fft", "auto"):
            result = getattr(signal, op)(x, y, mode, method=method)
            check_array(result, expected)


def test_large_integer_convolution():
    x = np.array([2**52 + 1] * 512)
    y = np.array([1, -1] * 256)
    assert signal.choose_conv_method(x, y) == "direct"
    expected = reference.convolve(x.tolist(), y.tolist(), method="direct")
    assert signal.convolve(x, y).tolist() == expected.tolist()
