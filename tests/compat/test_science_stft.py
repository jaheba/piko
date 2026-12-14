"""Short-time Fourier analysis and reconstruction against SciPy."""

from itertools import permutations

import numpy
import pytest
from piko.science import signal
from scipy import signal as reference

from piko import np


def compare(actual, expected):
    for value, target in zip(actual, expected, strict=True):
        assert isinstance(value, np.ndarray)
        assert value.shape == target.shape
        assert str(value.dtype) == str(target.dtype)
        tolerance = 2e-5 if target.dtype in ("float32", "complex64") else 2e-12
        numpy.testing.assert_allclose(
            value.tolist(), target, rtol=tolerance, atol=tolerance
        )


@pytest.mark.parametrize(
    "boundary", ["zeros", "even", "odd", "constant", None]
)
@pytest.mark.parametrize("padded", [True, False])
@pytest.mark.parametrize("n,nfft", [(7, None), (8, None), (9, 17), (7, 16)])
def test_extension(boundary, padded, n, nfft):
    x = numpy.random.default_rng(42).normal(size=(2, 67, 3))
    opts = {
        "fs": 21.5,
        "window": "hamming",
        "nperseg": n,
        "nfft": nfft,
        "noverlap": 3,
    }
    params = dict(**opts, boundary=boundary, padded=padded, axis=1)
    actual = signal.stft(np.array(x.tolist())[:, ::-1], **params)
    expected = reference.stft(x[:, ::-1], **params)
    compare(actual, expected)
    inverse = dict(**opts, boundary=boundary is not None, freq_axis=1)
    compare(
        signal.istft(actual[2], **inverse),
        reference.istft(expected[2], **inverse),
    )


@pytest.mark.parametrize(
    "dtype", ["float32", "int16", "complex64", "complex128"]
)
@pytest.mark.parametrize("scaling", ["psd", "spectrum"])
def test_precision(dtype, scaling):
    rng = numpy.random.default_rng(24)
    x = rng.normal(size=89) * 5
    onesided = not dtype.startswith("complex")
    if not onesided:
        x = x + 1j * rng.normal(size=x.shape)
    x = x.astype(dtype)
    kwargs = {
        "window": numpy.hamming(11).tolist(),
        "fs": 100,
        "nperseg": 11,
        "scaling": scaling,
    }
    actual = signal.stft(
        np.array(x.tolist(), dtype=dtype), return_onesided=onesided, **kwargs
    )
    expected = reference.stft(x, return_onesided=onesided, **kwargs)
    compare(actual, expected)
    inv = signal.istft(actual[2], input_onesided=onesided, **kwargs)
    compare(
        inv, reference.istft(expected[2], input_onesided=onesided, **kwargs)
    )
    numpy.testing.assert_allclose(inv[1].tolist()[: len(x)], x, atol=2e-5)


@pytest.mark.parametrize("freq,time", list(permutations(range(3), 2)))
def test_synthesis_axes(freq, time):
    rng = numpy.random.default_rng(33)
    z = rng.normal(size=(4, 17, 7)) + 1j * rng.normal(size=(4, 17, 7))
    z = numpy.moveaxis(z, (-2, -1), (freq, time))
    kwargs = {"time_axis": time, "freq_axis": freq, "fs": 44}
    compare(signal.istft(z.tolist(), **kwargs), reference.istft(z, **kwargs))


@pytest.mark.parametrize(
    "mode", ["psd", "complex", "magnitude", "angle", "phase"]
)
@pytest.mark.parametrize("axis", [0, -1])
@pytest.mark.parametrize("scaling", ["density", "spectrum"])
def test_spectrogram(mode, axis, scaling):
    x = numpy.random.default_rng(25).normal(size=(23, 31))
    opts = {
        "mode": mode,
        "nperseg": 11,
        "axis": axis,
        "scaling": scaling,
        "detrend": "linear",
    }
    compare(
        signal.spectrogram(x.tolist(), **opts),
        reference.spectrogram(x, **opts),
    )


@pytest.mark.parametrize(
    "window", ["hann", "boxcar", "blackman", [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]]
)
def test_overlap(window):
    for overlap in range(6):
        assert signal.check_COLA(window, 6, overlap) == reference.check_COLA(
            window, 6, overlap
        )
        assert signal.check_NOLA(window, 6, overlap) == reference.check_NOLA(
            window, 6, overlap
        )


def test_defaults_and_warnings():
    x = numpy.random.default_rng(30).normal(size=1024)
    compare(signal.spectrogram(x.tolist()), reference.spectrogram(x))
    result = signal.stft(x.tolist())
    compare(result, reference.stft(x))
    numpy.testing.assert_allclose(
        signal.istft(result[2])[1].tolist(), x, atol=1e-14
    )
    with pytest.warns(UserWarning, match="NOLA"):
        signal.istft(result[2], noverlap=0)
    with pytest.warns(UserWarning, match="complex"):
        assert signal.stft([1j, 2j, 3j, 4j], nperseg=4)[2].shape == (4, 3)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"noverlap": 4},
        {"nfft": 3},
        {"scaling": "density"},
        {"boundary": "invalid"},
        {"fs": 0},
        {"detrend": True},
    ],
)
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        signal.stft([1, 2, 3, 4], nperseg=4, **kwargs)


def test_invalid_inverse():
    with pytest.raises(ValueError):
        signal.istft([1, 2])
    with pytest.raises(ValueError):
        signal.istft([[1, 2], [3, 4]], time_axis=1, freq_axis=-1)
    with pytest.raises(ValueError):
        signal.istft([[1, 2], [3, 4]], nfft=10)
