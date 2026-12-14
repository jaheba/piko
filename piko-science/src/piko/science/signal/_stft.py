"""Short-time Fourier analysis and weighted overlap-add synthesis."""

import cmath
import math
import operator
import warnings
from itertools import batched
from statistics import median

from piko.np._array import _axis_index, _view
from piko.np._dtype import _promote
from piko.science._axis import Vectors, floats, numeric_array
from piko.science._fft import forward, inverse, real_forward, real_inverse
from piko.science.fft import fftfreq, rfftfreq
from piko.science.signal._iir import _pad
from piko.science.signal._spectral import _power, _segment, _window


def _hop(length, noverlap):
    overlap = operator.index(noverlap)
    if not 0 <= overlap < length:
        raise ValueError("noverlap must be between zero and nperseg-1")
    return length - overlap


def _weights(window, nperseg):
    n = operator.index(nperseg)
    if n < 1:
        raise ValueError("nperseg must be positive")
    return _window(window, n, n)


def _bins(window, nperseg, noverlap, square):
    weights = _weights(window, nperseg)
    step = _hop(len(weights), noverlap)
    totals = [0.0] * step
    for i, w in enumerate(weights):
        totals[i % step] += w * w if square else w
    return totals


def check_COLA(window, nperseg, noverlap, tol=1e-10):
    """Test whether overlapping windows sum to a constant."""
    totals = _bins(window, nperseg, noverlap, False)
    center = median(totals)
    return max(abs(v - center) for v in totals) < tol


def check_NOLA(window, nperseg, noverlap, tol=1e-10):
    """Test whether overlapping squared windows cover every sample."""
    return min(_bins(window, nperseg, noverlap, True)) > tol


def _normalization(weights, fs, scaling):
    if fs <= 0:
        raise ValueError("fs must be positive")
    if scaling == "spectrum":
        scale = sum(weights)
    elif scaling == "psd":
        scale = math.sqrt(fs * math.sumprod(weights, weights))
    else:
        raise ValueError("Expected spectrum or psd scaling")
    if not scale:
        raise ValueError("Window has zero normalization")
    return scale


def _extend(row, width, boundary, extra):
    if boundary == "zeros":
        return (0.0,) * width + row + (0.0,) * (width + extra)
    return _pad(row, width, boundary) + (0.0,) * extra


def _phase(spectrum):
    # Unwrap each frame independently along frequency.
    offset = previous = 0.0
    for value in spectrum:
        angle = cmath.phase(value)
        change = angle - previous
        if change > math.pi:
            offset -= math.tau
        elif change < -math.pi:
            offset += math.tau
        yield angle + offset
        previous = angle


def _analysis(
    x,
    fs,
    window,
    nperseg,
    noverlap,
    nfft,
    detrend,
    return_onesided,
    boundary,
    padded,
    axis,
    scaling,
    mode,
    overlap_divisor,
):
    if boundary not in ("zeros", "even", "odd", "constant", None):
        raise ValueError("Invalid boundary mode")
    if detrend not in (False, "constant", "linear"):
        raise ValueError("Expected constant, linear or disabled detrending")
    rows = Vectors.along(numeric_array(x), axis)
    weights = _window(window, nperseg, rows.length)
    n = len(weights)
    step = _hop(n, n // overlap_divisor if noverlap is None else noverlap)
    size = n if nfft is None else operator.index(nfft)
    if size < n:
        raise ValueError("nfft must be at least nperseg")
    scale = 1 / abs(_normalization(weights, fs, scaling))
    if return_onesided and rows.dtype.kind == "c":
        warnings.warn(
            "Input data is complex, switching to return_onesided=False",
            UserWarning,
            stacklevel=3,
        )
        return_onesided = False
    transform = real_forward if return_onesided else forward
    freq = (rfftfreq if return_onesided else fftfreq)(size, 1 / fs)
    width = n // 2 if boundary is not None else 0
    span = rows.length + 2 * width - n
    extra = -span % step if padded else 0
    starts = range(0, span + extra + 1, step)
    origin = n / 2 if boundary is None else 0
    times = floats([(i + origin) / fs for i in starts], (len(starts),))
    if mode == "psd":
        factors = [scale * scale] * freq.size
        if return_onesided:
            for k in range(1, (size + 1) // 2):
                factors[k] *= 2

    data = []
    for row in rows:
        values = _extend(row, width, boundary, extra)
        for start in starts:
            frame = _segment(
                values[start : start + n], weights, detrend, size, transform
            )
            if mode == "complex":
                data.extend(z * scale for z in frame)
            elif mode == "psd":
                data.extend(_power(z) * f for z, f in zip(frame, factors))
            elif mode == "magnitude":
                data.extend(abs(z) * scale for z in frame)
            elif mode == "angle":
                data.extend(map(cmath.phase, frame))
            else:
                data.extend(_phase(frame))

    shape = rows.outer + (len(starts), freq.size)
    result = _view(
        data, shape, "complex128" if mode == "complex" else "float64"
    )
    if _promote(rows.dtype, "complex64") == "complex64":
        result = result.astype("complex64" if mode == "complex" else "float32")
    axes = list(range(result.ndim))
    axes.insert(rows.axis, axes.pop())
    return freq, times, result.transpose(axes)


def stft(
    x,
    fs=1.0,
    window="hann_periodic",
    nperseg=256,
    noverlap=None,
    nfft=None,
    detrend=False,
    return_onesided=True,
    boundary="zeros",
    padded=True,
    axis=-1,
    scaling="spectrum",
):
    """Return frequencies, frame centers and complex windowed spectra."""
    return _analysis(
        x,
        fs,
        window,
        nperseg,
        noverlap,
        nfft,
        detrend,
        return_onesided,
        boundary,
        padded,
        axis,
        scaling,
        "complex",
        2,
    )


def spectrogram(
    x,
    fs=1.0,
    window=("tukey_periodic", 0.25),
    nperseg=None,
    noverlap=None,
    nfft=None,
    detrend="constant",
    return_onesided=True,
    scaling="density",
    axis=-1,
    mode="psd",
):
    """Analyze complete frames without boundary extension or padding."""
    if scaling not in ("density", "spectrum"):
        raise ValueError("Expected density or spectrum scaling")
    if mode not in ("psd", "complex", "magnitude", "angle", "phase"):
        raise ValueError("Invalid spectrogram mode")
    return _analysis(
        x,
        fs,
        window,
        nperseg,
        noverlap,
        nfft,
        detrend,
        return_onesided,
        None,
        False,
        axis,
        "psd" if scaling == "density" else scaling,
        mode,
        8,
    )


def _overlap_factors(weights, starts, trim, scale):
    # The window coverage is identical for every channel. Compute it once.
    n = len(weights)
    norm = [0.0] * (starts[-1] + n)
    squares = [w * w for w in weights]
    for start in starts:
        for i, square in enumerate(squares, start):
            norm[i] += square
    if trim:
        norm = norm[n // 2 : -(n // 2)]
    if any(v <= 1e-10 for v in norm):
        warnings.warn(
            "NOLA condition failed, reconstruction may be incomplete",
            UserWarning,
            stacklevel=3,
        )
    return [scale / v if v > 1e-10 else scale for v in norm]


def istft(
    Zxx,
    fs=1.0,
    window="hann_periodic",
    nperseg=None,
    noverlap=None,
    nfft=None,
    input_onesided=True,
    boundary=True,
    time_axis=-1,
    freq_axis=-2,
    scaling="spectrum",
):
    """Reconstruct samples from short-time spectra by weighted overlap-add."""
    z = numeric_array(Zxx)
    if z.ndim < 2:
        raise ValueError("Expected at least two dimensions")
    time = _axis_index(time_axis, z.ndim)
    freq = _axis_index(freq_axis, z.ndim)
    if time == freq:
        raise ValueError("Time and frequency axes must be different")
    bins, frames = z.shape[freq], z.shape[time]
    if not bins or not frames:
        raise ValueError("Expected nonempty spectra")
    inferred = 2 * (bins - 1) if input_onesided else bins
    n = inferred if nperseg is None else operator.index(nperseg)
    if nfft is None:
        # Even and odd lengths can share a one-sided bin count.
        size = n if input_onesided and n == inferred + 1 else inferred
    else:
        size = operator.index(nfft)
    if size < n or bins != (size // 2 + 1 if input_onesided else size):
        raise ValueError(
            "nfft must accommodate the window and match the spectrum"
        )
    weights = _weights(window, n)
    step = _hop(n, n // 2 if noverlap is None else noverlap)
    scale = _normalization(weights, fs, scaling) / size
    starts = range(0, frames * step, step)
    factors = _overlap_factors(weights, starts, boundary, scale)
    offset = n // 2 if boundary else 0
    axes = tuple(i for i in range(z.ndim) if i not in (time, freq))
    spectra = z.transpose(axes + (time, freq))
    rows = batched(spectra._flat(), bins, strict=True)
    data = []
    outer = spectra.shape[:-2]
    for _ in range(math.prod(outer)):
        samples = [0.0 if input_onesided else 0j] * (starts[-1] + n)
        for start in starts:
            frame = next(rows)
            values = (
                real_inverse(frame, size) if input_onesided else inverse(frame)
            )
            for i, weight in enumerate(weights):
                samples[start + i] += values[i] * weight
        data.extend(
            samples[i] * factor for i, factor in enumerate(factors, offset)
        )

    result = _view(
        data,
        outer + (len(factors),),
        "float64" if input_onesided else "complex128",
    )
    if _promote(z.dtype, "complex64") == "complex64":
        result = result.astype("float32" if input_onesided else "complex64")
    order = list(range(result.ndim))
    order.insert(time - (freq < time), order.pop())
    result = result.transpose(order)
    # SciPy's legacy istft reports times for the first output dimension.
    length = result.shape[0]
    return floats([i / fs for i in range(length)], (length,)), result
