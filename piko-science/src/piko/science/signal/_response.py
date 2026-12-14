"""Evaluate discrete-time transfer functions on the unit circle."""

import cmath
import math
import operator

from piko.np._array import _view
from piko.science._axis import numeric_array, real_array
from piko.science._fft import forward, real_forward
from piko.science.signal._iir import _sections


def _grid(worN, whole, fs, include_nyquist=False):
    fs = float(fs)
    if not math.isfinite(fs) or fs <= 0:
        raise ValueError("Sampling frequency must be finite and positive")
    if worN is None:
        worN = 512
    try:
        n = operator.index(worN)
    except TypeError:
        array = real_array(worN)
        if array.ndim > 1:
            raise ValueError("Expected scalar or vector frequencies") from None
        values = list(map(float, array._flat()))
        size = 0
    else:
        if n < 0:
            raise ValueError("Expected a nonnegative frequency count")
        size = n if whole else 2 * (n - int(include_nyquist and n > 1))
        values = [i * (fs / size) for i in range(n)]
    return _view(values, (len(values),), "float64"), size


def _vector(x):
    values = numeric_array(x)
    if values.ndim > 1:
        raise ValueError("Expected scalar or vector coefficients")
    return list(values._flat())


def _evaluate(coeffs, point):
    value = 0j
    for coefficient in reversed(coeffs):
        value = value * point + coefficient
    return value


def _ratio(num, den):
    if den:
        return num / den

    def component(x):
        return math.copysign(math.inf, x) if x else math.nan

    return complex(component(num.real), component(num.imag))


def _response(w, fs, kernel):
    factor = math.tau / float(fs)
    result = [kernel(cmath.rect(1.0, factor * f)) for f in w._flat()]
    return _view(result, w.shape, "complex128")


def freqz(
    b,
    a=1,
    worN=512,
    whole=False,
    plot=None,
    fs=math.tau,
    include_nyquist=False,
):
    """Evaluate the response of one digital filter in coefficient form."""
    b, a = _vector(b), _vector(a)
    if not b or not a:
        raise ValueError("Expected nonempty filter coefficients")
    w, size = _grid(worN, whole, fs, include_nyquist)
    if len(a) == 1 and size >= len(b) >= 32:
        # A uniformly sampled FIR response is a zero-padded DFT.
        transform = (
            forward if whole or isinstance(b[0], complex) else real_forward
        )
        bins = transform(b + [0.0] * (size - len(b)))
        result = [_ratio(complex(v), a[0]) for v in bins[: w.size]]
        h = _view(result, w.shape, "complex128")
    else:

        def response(z):
            inv = z.conjugate()
            return _ratio(_evaluate(b, inv), _evaluate(a, inv))

        h = _response(w, fs, response)
    if plot is not None:
        plot(w, h)
    return w, h


def freqz_zpk(z, p, k, worN=512, whole=False, fs=math.tau):
    """Evaluate a digital filter specified by zeros, poles and gain."""
    zeros, poles = _vector(z), _vector(p)
    gain = complex(k)
    w, _ = _grid(worN, whole, fs)

    def response(point):
        num = math.prod((point - z for z in zeros), start=gain)
        den = math.prod((point - p for p in poles), start=1.0)
        return _ratio(num, den)

    return w, _response(w, fs, response)


def freqz_sos(sos, worN=512, whole=False, fs=math.tau):
    """Evaluate the combined digital response of second-order sections."""
    sections, _ = _sections(sos)
    w, _ = _grid(worN, whole, fs)

    def response(z):
        inv = z.conjugate()
        gain = 1 + 0j
        for (b0, b1, b2), (_, a1, a2) in sections:
            gain *= _ratio(
                (b2 * inv + b1) * inv + b0, (a2 * inv + a1) * inv + 1
            )
        return gain

    return w, _response(w, fs, response)
