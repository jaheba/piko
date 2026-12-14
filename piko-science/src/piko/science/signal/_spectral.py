"""Segmented Fourier estimates using bounded storage for mean averaging."""

import math
import operator
import warnings
from statistics import median

from piko.science._axis import Vectors, numeric_array, real_array
from piko.science._fft import forward, inverse, real_forward
from piko.science.fft import fftfreq, rfftfreq
from piko.science.signal._filter import _trend
from piko.science.signal.windows import get_window


def hilbert(x, N=None, axis=-1):
    """Return the analytic signal by removing negative frequencies."""
    vectors = Vectors.along(real_array(x), axis)
    n = vectors.length if N is None else operator.index(N)
    if n <= 0:
        raise ValueError("N must be positive")
    data = []
    for row in vectors:
        padded = row[:n] + (0.0,) * max(0, n - len(row))
        spectrum = real_forward(padded)
        for k in range(1, (n + 1) // 2):
            spectrum[k] *= 2
        spectrum.extend([0j] * (n - len(spectrum)))
        data.extend(z / n for z in inverse(spectrum))
    return vectors.restore(
        data,
        n,
        dtype="complex64" if vectors.dtype == "float32" else "complex128",
    )


def _window(window, nperseg, length):
    if isinstance(window, (str, tuple)):
        n = 256 if nperseg is None else operator.index(nperseg)
        if n > length:
            warnings.warn(
                f"nperseg={n} exceeds signal length, using {length}",
                UserWarning,
                stacklevel=4,
            )
            n = length
        if n < 1:
            raise ValueError("nperseg must be positive")
        return tuple(get_window(window, n)._flat())
    values = real_array(window)
    if values.ndim != 1 or not 1 <= values.size <= length:
        raise ValueError(
            "Expected a nonempty window no longer than the signal"
        )
    if nperseg is not None and nperseg != values.size:
        raise ValueError("Window length must match nperseg")
    return tuple(values._flat())


def _segment(row, window, trend, nfft, transform):
    n = len(window)
    if trend is False:
        values = [v * w for v, w in zip(row, window)]
    elif trend == "constant" or n == 1:
        mean = sum(row) / n
        values = [(v - mean) * w for v, w in zip(row, window)]
    else:
        mean, mid, slope = _trend(row)
        values = [
            (v - mean - (i - mid) * slope) * w
            for i, (v, w) in enumerate(zip(row, window))
        ]
    values.extend([0.0] * (nfft - n))
    return transform(values)


def _power(z):
    return z.real * z.real + z.imag * z.imag


def _estimate(x, y, window, step, trend, nfft, onesided, average, coherence):
    n = len(window)
    size = nfft // 2 + 1 if onesided else nfft
    transform = real_forward if onesided else forward
    total = [0.0] * size
    if coherence:
        power_x, power_y = [0.0] * size, [0.0] * size
    if average == "median":
        segments = []
    starts = range(0, len(x) - n + 1, step)
    for i in starts:
        left = _segment(x[i : i + n], window, trend, nfft, transform)
        if y is None:
            spectrum = list(map(_power, left))
        else:
            right = _segment(y[i : i + n], window, trend, nfft, transform)
            spectrum = [a.conjugate() * b for a, b in zip(left, right)]
            if coherence:
                for k in range(size):
                    power_x[k] += _power(left[k])
                    power_y[k] += _power(right[k])
        if average == "median":
            segments.append(spectrum)
        else:
            for k, value in enumerate(spectrum):
                total[k] += value
    if coherence:
        return [
            _power(v) / a / b if a and b else math.nan
            for v, a, b in zip(total, power_x, power_y)
        ]
    if average == "median":
        # Expected median of unit-mean exponential samples.
        bias = 1 + sum(1 / (k + 1) - 1 / k for k in range(2, len(starts), 2))
        if y is None:
            return [median(column) / bias for column in zip(*segments)]
        return [
            complex(
                median(v.real for v in column), median(v.imag for v in column)
            )
            / bias
            for column in zip(*segments)
        ]
    return [v / len(starts) for v in total]


def _spectral(
    x,
    y,
    fs,
    window,
    nperseg,
    noverlap,
    nfft,
    detrend,
    return_onesided,
    scaling,
    axis,
    average,
    *,
    coherence=False,
    periodogram=False,
):
    if detrend not in (False, "constant", "linear"):
        raise ValueError("Expected constant, linear or disabled detrending")
    if scaling not in ("density", "spectrum") or average not in (
        "mean",
        "median",
    ):
        raise ValueError("Invalid spectral scaling or averaging method")
    if fs <= 0:
        raise ValueError("fs must be positive")
    xs = Vectors.along(numeric_array(x), axis)
    ys = Vectors.along(numeric_array(y), axis) if y is not None else None
    if ys is not None and xs.shape != ys.shape:
        raise ValueError("Signals must have equal shape")
    length = xs.length
    if not length:
        raise ValueError("Expected nonempty signals")
    if nfft is not None:
        nfft = operator.index(nfft)
    if periodogram:
        nperseg = length if nfft is None else min(nfft, length)
        length = nperseg
    weights = _window(window, nperseg, length)
    n = len(weights)
    overlap = n // 2 if noverlap is None else operator.index(noverlap)
    if not 0 <= overlap < n:
        raise ValueError("noverlap must be between zero and nperseg-1")
    if nfft is None:
        nfft = n
    if nfft < n:
        raise ValueError("nfft must be at least nperseg")
    onesided = (
        return_onesided
        and xs.dtype.kind != "c"
        and (ys is None or ys.dtype.kind != "c")
    )
    frequencies = (rfftfreq if onesided else fftfreq)(nfft, 1 / fs)
    scale = (
        fs * math.sumprod(weights, weights)
        if scaling == "density"
        else sum(weights) ** 2
    )
    if not scale:
        raise ValueError("Window has zero normalization")
    factors = [1 / scale] * frequencies.size
    if onesided:
        for i in range(1, (nfft + 1) // 2):
            factors[i] *= 2
    right = iter(ys) if ys is not None else None
    data = []
    for row in xs:
        other = None if right is None else next(right)
        estimate = _estimate(
            row[:length],
            other,
            weights,
            n - overlap,
            detrend,
            nfft,
            onesided,
            average,
            coherence,
        )
        if coherence:
            data.extend(estimate)
        else:
            data.extend(v * c for v, c in zip(estimate, factors))
    single = xs.dtype in ("float32", "complex64") and (
        ys is None or ys.dtype in ("float32", "complex64")
    )
    if ys is not None and not coherence:
        dtype = "complex64" if single else "complex128"
    else:
        dtype = "float32" if single else "float64"
    return frequencies, xs.restore(data, frequencies.size, dtype=dtype)


def periodogram(
    x,
    fs=1.0,
    window="boxcar",
    nfft=None,
    detrend="constant",
    return_onesided=True,
    scaling="density",
    axis=-1,
):
    """Estimate a power spectrum from a single windowed record."""
    return _spectral(
        x,
        None,
        fs,
        window,
        None,
        0,
        nfft,
        detrend,
        return_onesided,
        scaling,
        axis,
        "mean",
        periodogram=True,
    )


def welch(
    x,
    fs=1.0,
    window="hann_periodic",
    nperseg=None,
    noverlap=None,
    nfft=None,
    detrend="constant",
    return_onesided=True,
    scaling="density",
    axis=-1,
    average="mean",
):
    """Average overlapping periodograms to estimate power spectral density."""
    return _spectral(
        x,
        None,
        fs,
        window,
        nperseg,
        noverlap,
        nfft,
        detrend,
        return_onesided,
        scaling,
        axis,
        average,
    )


def csd(
    x,
    y,
    fs=1.0,
    window="hann_periodic",
    nperseg=None,
    noverlap=None,
    nfft=None,
    detrend="constant",
    return_onesided=True,
    scaling="density",
    axis=-1,
    average="mean",
):
    """Estimate the cross spectral density of two equal-shaped signals."""
    return _spectral(
        x,
        None if x is y else y,
        fs,
        window,
        nperseg,
        noverlap,
        nfft,
        detrend,
        return_onesided,
        scaling,
        axis,
        average,
    )


def coherence(
    x,
    y,
    fs=1.0,
    window="hann_periodic",
    nperseg=None,
    noverlap=None,
    nfft=None,
    detrend="constant",
    axis=-1,
):
    """Estimate magnitude-squared coherence from shared segment transforms."""
    return _spectral(
        x,
        y,
        fs,
        window,
        nperseg,
        noverlap,
        nfft,
        detrend,
        True,
        "density",
        axis,
        "mean",
        coherence=True,
    )
