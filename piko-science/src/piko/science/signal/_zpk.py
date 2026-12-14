"""Frequency substitutions for filters in zero-pole-gain form."""

import cmath
import math

from piko.science._axis import numeric_array

from piko import np


def roots(values):
    data = numeric_array(values)
    if data.ndim > 1:
        raise ValueError("Expected a vector of roots")
    if not all(map(cmath.isfinite, data._flat())):
        raise ValueError("Filter roots must be finite")
    return list(data._flat())


def _positive(value):
    x = float(value)
    if not (x > 0 and math.isfinite(x)):
        raise ValueError("Frequency must be positive and finite")
    return x


def _degree(z, p):
    degree = len(p) - len(z)
    if degree < 0:
        raise ValueError(
            "A proper filter requires at least as many poles as zeros"
        )
    return degree


def _product(values):
    # Keep a power of two separate so a large numerator and denominator
    # can cancel before either product overflows.
    mantissa, exponent = 1.0, 0
    for value in values:
        mantissa *= value
        power = math.frexp(abs(mantissa))[1]
        if abs(power) > 400:
            mantissa = complex(
                math.ldexp(mantissa.real, -power),
                math.ldexp(mantissa.imag, -power),
            )
            exponent += power
    return mantissa, exponent


def gain_ratio(gain, numerators, denominators):
    a, e = _product(numerators)
    b, f = _product(denominators)
    if not b:
        raise ValueError("Transformation singular at a filter pole")
    m, h = math.frexp(gain)
    return math.ldexp(m * (a / b).real, e - f + h)


def _quadratics(values, center, width, stop):
    # Each prototype root maps to two roots with product center**2.
    # Recover the smaller via that identity when direct subtraction cancels.
    first, second = [], []
    for v in values:
        half = (width / 2) / v if stop else (width / 2) * v
        delta = cmath.sqrt(half * half - center * center)
        if not v.imag and delta.imag:
            # Preserve the ordering of real poles through the branch cut.
            sign = -v.real if stop and isinstance(v, complex) else v.real
            delta = complex(0, math.copysign(abs(delta.imag), sign))
        a, b = half + delta, half - delta
        if abs(a) > abs(b):
            b = (center / a) * center
        else:
            a = (center / b) * center
        first.append(a)
        second.append(b)
    return first + second


def _bilinear(z, p, k, rate, scale, degree):
    gain = gain_ratio(
        k, [rate - x for x in z] + [scale] * degree, (rate - x for x in p)
    )
    zeros = [(rate + x) / (rate - x) for x in z]
    zeros.extend([-1.0] * (len(p) - len(z)))
    poles = [(rate + x) / (rate - x) for x in p]
    return zeros, poles, gain


def transform(z, p, k, center, width, stop, digital=False):
    """Apply a lowpass substitution and optional normalized bilinear map."""
    degree = _degree(z, p)
    if stop:
        if 0 in z or 0 in p:
            raise ValueError("Cannot invert a root at zero")
        k = gain_ratio(k, (-v for v in z), (-v for v in p))
    if width is None:
        if stop:
            z = [center / v for v in z] + [0.0] * degree
            p = [center / v for v in p]
        else:
            z = [center * v for v in z]
            p = [center * v for v in p]
        scale = center
    else:
        z = _quadratics(z, center, width, stop)
        p = _quadratics(p, center, width, stop)
        if stop:
            z.extend([1j * center] * degree + [-1j * center] * degree)
        else:
            z.extend([0j] * degree)
        scale = width
    if stop:
        scale = 1.0
    if digital:
        return _bilinear(z, p, k, 1.0, scale, degree)
    return z, p, gain_ratio(k, [scale] * degree, ())


def as_arrays(z, p, k):
    return np.array(z), np.array(p), k


def lp2lp_zpk(z, p, k, wo=1.0):
    """Scale a lowpass prototype to an angular cutoff wo."""
    return as_arrays(
        *transform(roots(z), roots(p), k, _positive(wo), None, False)
    )


def lp2hp_zpk(z, p, k, wo=1.0):
    """Invert a lowpass prototype to obtain a highpass filter."""
    return as_arrays(
        *transform(roots(z), roots(p), k, _positive(wo), None, True)
    )


def lp2bp_zpk(z, p, k, wo=1.0, bw=1.0):
    """Transform a lowpass prototype to a bandpass centered at wo."""
    return as_arrays(
        *transform(roots(z), roots(p), k, _positive(wo), _positive(bw), False)
    )


def lp2bs_zpk(z, p, k, wo=1.0, bw=1.0):
    """Transform a lowpass prototype to a bandstop centered at wo."""
    return as_arrays(
        *transform(roots(z), roots(p), k, _positive(wo), _positive(bw), True)
    )


def bilinear_zpk(z, p, k, fs):
    """Map an analog filter to a digital filter without prewarping."""
    z, p = roots(z), roots(p)
    _degree(z, p)
    rate = 2 * _positive(fs)
    if rate in z:
        raise ValueError("Transformation singular at a filter zero")
    return as_arrays(*_bilinear(z, p, k, rate, 1.0, 0))
