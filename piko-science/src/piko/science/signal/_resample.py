"""Fourier resampling of periodic sequences."""

import operator

from piko.np._dtype import _promote
from piko.science._axis import Vectors, floats, numeric_array, real_array
from piko.science._fft import forward, inverse, real_forward, real_inverse
from piko.science.signal.windows import get_window


def _window(window, n, real):
    if callable(window):
        from piko.science.fft import fftfreq

        window = window(fftfreq(n))
    if isinstance(window, (str, tuple, float, int)):
        window = get_window(window, n)
        values = list(window._flat())
        # fftshift rotates the last floor(n/2) samples to the front.
        # The direction matters for odd lengths and complex signals.
        cut = (n + 1) // 2
        values = values[cut:] + values[:cut]
    else:
        window = numeric_array(window)
        if window.shape != (n,):
            raise ValueError("The frequency window must match the sample axis")
        values = list(window._flat())
    if real:
        # A one-sided real transform represents a conjugate pair. Weight
        # each pair by the mean of its positive and negative frequencies.
        values = [values[0]] + [
            (values[i] + values[-i]) * 0.5 for i in range(1, n // 2 + 1)
        ]
    return values, window.dtype


def _resize(bins, n, m, real):
    count = min(n, m)
    half = count // 2
    # The unpaired Nyquist bin in an even transform splits into two when
    # upsampling. Downsampling merges the same pair into a single bin.
    if real:
        out = bins[: half + 1]
        if count % 2 == 0 and n != m:
            out[-1] *= 2 if n > m else 0.5
        out.extend([0j] * (m // 2 - half))
        return real_inverse(out, m)

    right = (count - 1) // 2
    out = bins[: half + 1] + [0j] * (m - count)
    if right:
        out.extend(bins[-right:])
    if count % 2 == 0:
        if n > m:
            out[half] += bins[-half]
        elif m > n:
            out[half] *= 0.5
            out[-half] = out[half]
    return inverse(out)


def resample(x, num, t=None, axis=0, window=None, domain="time"):
    """Resize a periodic signal in the Fourier domain and optionally return times."""
    rows = Vectors.along(numeric_array(x), axis)
    num = operator.index(num)
    n = rows.length
    if n < 1 or num < 1:
        raise ValueError("Expected positive input and output lengths")
    if domain not in ("time", "freq"):
        raise ValueError("domain must be 'time' or 'freq'")
    real = domain == "time" and rows.dtype.kind != "c"
    dtype = "float32" if rows.dtype == "float32" else "float64"
    if not real:
        dtype = (
            "complex64"
            if rows.dtype in ("float32", "complex64")
            else "complex128"
        )
    if window is not None:
        weights, weight_dtype = _window(window, n, real)
        if not real:
            dtype = _promote(dtype, weight_dtype)

    result = []
    transform = real_forward if real else forward
    for row in rows:
        bins = transform(row) if domain == "time" else list(row)
        if window is not None:
            bins = [v * w for v, w in zip(bins, weights, strict=True)]
        result.extend(v / n for v in _resize(bins, n, num, real))
    output = rows.restore(result, num, dtype=dtype)
    if t is None:
        return output
    t = real_array(t)
    if t.ndim != 1 or t.size < 2:
        raise ValueError("Expected at least two sample times")
    first = float(t[0])
    step = (float(t[1]) - first) * n / num
    return output, floats([first + i * step for i in range(num)], (num,))
