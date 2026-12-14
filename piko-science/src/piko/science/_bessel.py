"""Cylindrical Bessel functions of orders zero and one for real inputs."""

import cmath
import math
from functools import lru_cache

_LOG_CONSTANT = -0.11593151565841245  # Euler's constant minus log(2)
_ROOT_PI = math.sqrt(math.pi)


def _coefficients(order):
    # DLMF 10.17.1. The same coefficients serve the asymptotic series
    # for Hankel, I and K, with different signs or powers of i.
    values = []
    c = 1.0
    for k in range(1, 41):
        c *= (4 * order * order - (2 * k - 1) ** 2) / (8 * k)
        values.append(c)
    return tuple(values)


_COEFFICIENTS = _coefficients(0), _coefficients(1)


def _asymptotic(inverse, order):
    value = 1.0
    power = inverse
    for c in _COEFFICIENTS[order]:
        term = c * power
        value += term
        if abs(term) < 2e-17:
            break
        power *= inverse
    return value


def _series(x, order, modified):
    # Positive terms for I and alternating terms for J. Use the latter
    # only at small arguments, where cancellation is modest.
    z = x * x / 4
    if not modified:
        z = -z
    term = total = x / 2 if order else 1.0
    for k in range(1, 64):
        term *= z / (k * (k + order))
        total += term
        if abs(term) <= 1e-17 * abs(total):
            break
    return total


def _logarithmic(x, order, modified):
    # Logarithmic part shared by Y and K (DLMF 10.8 and 10.31).
    # Subtract the average of H_k and H_(k+order) in each term.
    z = x * x / 4
    if not modified:
        z = -z
    base = math.log(x) + _LOG_CONSTANT
    term = x / 2 if order else 1.0
    value = term * (base - order / 2)
    harmonic = 0.0
    for k in range(1, 19):
        harmonic += 1 / k
        term *= z / (k * (k + order))
        value += term * (base - harmonic - order / (2 * (k + 1)))
        if abs(term) < 1e-19:
            break
    if modified:
        return 1 / x + value if order else -value
    return 2 / math.pi * value - ((2 / math.pi) / x if order else 0)


@lru_cache(maxsize=2)
def _gaussian(order):
    # Put t = 1 + s²/z in the integral over [1, infinity) for K
    # (DLMF 10.32.8). Removing exp(-z) leaves a Gaussian weight times
    # (1 + s²/(2z))**(order-1/2). At s=7 the neglected tail is < 1e-18.
    from piko.science.integrate._sampled import _gauss_legendre

    nodes, weights = _gauss_legendre(48)
    terms = []
    for node, w in zip(nodes, weights):
        t = (3.5 * (node + 1)) ** 2
        weight = w * math.exp(-t) * (2 * t if order else 1)
        terms.append((t / 2, weight))
    normalizer = sum(w for _, w in terms)
    return tuple((t, w / normalizer) for t, w in terms)


def _hankel(x, order):
    # H^(1) from K(-ix), DLMF 10.27.8. Form the phase by angle
    # addition so subtracting pi/4 cannot be lost when x is large.
    if x >= 20:
        factor = _asymptotic(1j / x, order)
    elif order:
        factor = sum(w * cmath.sqrt(1 + 1j * (t / x)) for t, w in _gaussian(1))
    else:
        factor = sum(w / cmath.sqrt(1 + 1j * (t / x)) for t, w in _gaussian(0))
    c, s = math.cos(x), math.sin(x)
    real, imag = c + s, s - c
    if x < 8e307:
        # (c+s)(s-c) = -cos(2x). Recompute the smaller component
        # without subtracting nearly equal trigonometric values.
        if abs(real) < abs(imag):
            real = -math.cos(2 * x) / imag
        else:
            imag = -math.cos(2 * x) / real
    phase = complex(imag, -real) if order else complex(real, imag)
    return phase * factor / (_ROOT_PI * math.sqrt(x))


def _k_scaled(x, order):
    if x >= 20:
        factor = _asymptotic(1 / x, order)
    elif order:
        factor = sum(w * math.sqrt(1 + t / x) for t, w in _gaussian(1))
    else:
        factor = sum(w / math.sqrt(1 + t / x) for t, w in _gaussian(0))
    return math.sqrt(math.pi / 2) * factor / math.sqrt(x)


@lru_cache(maxsize=72)
def _expansion(family, center):
    # Evaluate the Gaussian integrals only once per unit interval.
    # x f'' + f' + sign*x f = 0 generates Taylor coefficients about
    # the midpoint. The order-one function is the signed derivative.
    if family == "k":
        a, b = _k_scaled(center, 0), -_k_scaled(center, 1)
    elif family == "i":
        scale = math.exp(-center)
        a, b = (
            scale * _series(center, 0, True),
            scale * _series(center, 1, True),
        )
    else:
        h0, h1 = _hankel(center, 0), _hankel(center, 1)
        a, b = (h0.real, -h1.real) if family == "j" else (h0.imag, -h1.imag)
    sign = -1 if family in ("i", "k") else 1
    coeffs = [a, b]
    previous = 0
    for j in range(1, 28 if center < 4 else 19):
        c = -(j * j * b + sign * (center * a + previous)) / (
            center * j * (j + 1)
        )
        coeffs.append(c)
        previous, a, b = a, b, c
    direction = 1 if family == "i" else -1
    derivative = [direction * k * v for k, v in enumerate(coeffs) if k]
    return tuple(reversed(coeffs)), tuple(reversed(derivative))


def _local(x, family, order, scaled=False):
    center = int(x) + 0.5
    delta = x - center
    value = 0.0
    for c in _expansion(family, center)[order]:
        value = value * delta + c
    if family == "i":
        return value * math.exp(-delta if scaled else center)
    if family == "k":
        return value * math.exp(delta if scaled else -center)
    return value


def j(x, order):
    if not math.isfinite(x):
        return math.nan
    if abs(x) <= 2:
        return _series(x, order, False)
    value = (
        _local(abs(x), "j", order)
        if abs(x) < 20
        else _hankel(abs(x), order).real
    )
    return -value if order and x < 0 else value


def y(x, order):
    if x < 0 or not math.isfinite(x):
        return math.nan
    if x == 0:
        return -math.inf
    if x <= 2:
        return _logarithmic(x, order, False)
    return _local(x, "y", order) if x < 20 else _hankel(x, order).imag


def i(x, order, scaled):
    z = abs(x)
    if 2 < z < 20:
        value = _local(z, "i", order, scaled)
    elif z <= 2:
        value = _series(z, order, True)
        if scaled:
            value *= math.exp(-z)
    elif math.isinf(z):
        value = 0.0 if scaled else math.nan
    else:
        value = _asymptotic(-1 / z, order) / (
            math.sqrt(math.tau) * math.sqrt(z)
        )
        if not scaled:
            # exp(z) can overflow even when I(z) is representable.
            if z >= 715:
                value = math.inf
            else:
                half = math.exp(z / 2)
                value = value * half * half
    return -value if order and x < 0 else value


def k(x, order, scaled):
    if x < 0:
        return math.nan
    if not x:
        return math.inf
    if x <= 2:
        value = _logarithmic(x, order, True)
        return value * math.exp(x) if scaled else value
    if x < 20:
        return _local(x, "k", order, scaled)
    value = _k_scaled(x, order)
    return value if scaled else value * math.exp(-x)
