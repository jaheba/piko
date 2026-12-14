"""Analog frequency response and digital group delay."""

import cmath
import math
import operator
import sys
import warnings

from piko.np._array import _view
from piko.science._axis import real_array
from piko.science.signal._response import _evaluate, _grid, _ratio, _vector
from piko.science.signal._transfer import polynomial_roots


def _range(zeros, poles, n):
    # Place the endpoints on whole decades outside the finite breaks.
    # An integrator gets a unit reference frequency for the grid only.
    features = [v for v in (poles or [-1000.0]) if v.imag >= 0]
    features.extend(z for z in zeros if z.imag >= 0 and abs(z) < 1e5)
    if not features:
        raise ValueError("No nonnegative imaginary parts in frequency data")
    lo, hi = math.inf, 0.0
    for v in features:
        x = abs(v.real + (abs(v) < 1e-10))
        lo = min(lo, x + 2 * v.imag)
        hi = max(hi, 3 * x + 1.5 * v.imag)
    start = round(math.log10(0.1 * lo) - 0.5)
    end = round(math.log10(hi) + 0.5)
    if n < 0:
        raise ValueError("Frequency count must be nonnegative")
    step = (end - start) / (n - 1) if n > 1 else 0
    values = [10.0 ** (start + i * step) for i in range(n)]
    return _view(values, (n,), "float64")


def findfreqs(num, den, N, kind="ba"):
    """Build a logarithmic grid from analog coefficients or roots."""
    z, p = _vector(num), _vector(den)
    if kind == "ba":
        z, p = polynomial_roots(z), polynomial_roots(p)
    elif kind != "zp":
        raise ValueError("Expected ba or zp")
    return _range(z, p, operator.index(N))


def _analog_grid(b, a, worN, kind):
    if worN is None:
        worN = 200
    try:
        n = operator.index(worN)
    except TypeError:
        w = real_array(worN)
        if w.ndim > 1:
            raise ValueError("Expected scalar or vector frequencies") from None
        return _view(list(map(float, w._flat())), (w.size,), "float64")
    return findfreqs(b, a, n, kind)


def freqs(b, a, worN=200, plot=None):
    """Evaluate an analog transfer function along the imaginary axis."""
    b, a = _vector(b), _vector(a)
    if not b or not a:
        raise ValueError("Expected nonempty filter coefficients")
    w = _analog_grid(b, a, worN, "ba")
    b.reverse()
    a.reverse()
    values = [
        _ratio(_evaluate(b, 1j * v), _evaluate(a, 1j * v)) for v in w._flat()
    ]
    h = _view(values, w.shape, "complex128")
    if plot is not None:
        plot(w, h)
    return w, h


def freqs_zpk(z, p, k, worN=200):
    """Evaluate an analog filter supplied as zeros, poles and gain."""
    z, p = _vector(z), _vector(p)
    w = _analog_grid(z, p, worN, "zp")
    gain = complex(k)
    values = []
    for v in w._flat():
        num = math.prod((1j * v - root for root in z), start=gain)
        den = math.prod((1j * v - root for root in p), start=1.0)
        values.append(_ratio(num, den))
    return w, _view(values, w.shape, "complex128")


def _derivative(coeffs, x):
    # Simultaneous Horner evaluation of P(x) and x P'(x).
    value, derivative = 0j, 0j
    for coeff in reversed(coeffs):
        derivative = derivative * x + value
        value = value * x + coeff
    return value, derivative * x


def group_delay(system, w=512, whole=False, fs=math.tau):
    """Return digital group delay in samples at the requested frequencies."""
    b, a = map(_vector, system)
    if not a or not b:
        raise ValueError("Expected nonempty coefficient vectors")
    grid, _ = _grid(w, whole, fs)
    result = []
    near = singular = False
    # Compare each polynomial with its own coefficient norm so a small
    # overall gain alone cannot make the delay singular.
    eps = sys.float_info.epsilon
    b_floor = 4 * eps * sum(map(abs, b))
    a_floor = 4 * eps * sum(map(abs, a))
    for f in grid._flat():
        x = cmath.rect(1, -math.tau * f / fs)
        top, dt = _derivative(b, x)
        bottom, db = _derivative(a, x)
        if abs(top) <= b_floor or abs(bottom) <= a_floor:
            singular = True
            result.append(0.0)
        else:
            near |= abs(top * bottom) < 10 * sys.float_info.epsilon
            result.append((dt / top - db / bottom).real)
    if singular:
        warnings.warn("Singular group delay set to zero", stacklevel=2)
    elif near:
        warnings.warn(
            "Small denominator near a possible singularity", stacklevel=2
        )
    return grid, _view(result, grid.shape, "float64")
