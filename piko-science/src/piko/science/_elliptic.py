"""Legendre integrals and Jacobi functions for real arguments."""

import math
from functools import lru_cache

from piko.science._carlson import rd, rf, rg


def ellipkm1(p):
    """Complete first integral using the supplied complementary parameter."""
    if p == 0:
        return math.inf
    if not p > 0:
        return math.nan
    if math.isinf(p):
        return 0.0
    a, b = 1.0, math.sqrt(p)
    while abs(a - b) > 3e-16 * a:
        a, b = (a + b) / 2, math.sqrt(a * b)
    return math.pi / (a + b)


def ellipk(m):
    return ellipkm1(1 - m)


def ellipe(m):
    return 2 * rg(0, 1 - m, 1)


def _principal(phi, m, second):
    if m == 1:
        if second:
            return math.sin(phi)
        return math.asinh(math.tan(phi))
    if abs(phi) == math.pi / 2:
        return math.copysign(ellipe(m) if second else ellipk(m), phi)
    s, c = math.sin(phi), math.cos(phi)
    x = c * c
    y = x + (1 - m) * s * s
    result = rf(x, y, 1.0)
    if second:
        result -= m * s * s * (rd(x, y, 1.0) / 3)
    return s * result


def _incomplete(phi, m, second):
    if not m <= 1 or math.isnan(phi):
        return math.nan
    if not phi or m == 0 or math.isinf(phi):
        return float(phi)
    if m == -math.inf:
        return math.copysign(math.inf if second else 0.0, phi)
    if abs(phi) < math.pi / 2:
        return _principal(phi, m, second)
    if m == 1 and not second:
        return math.inf
    # Recover complete periods before evaluating the principal amplitude.
    rem = math.remainder(phi, math.pi)
    periods = round((phi - rem) / math.pi)
    complete = ellipe(m) if second else ellipk(m)
    return periods * (2 * complete) + _principal(rem, m, second)


def ellipkinc(phi, m):
    return _incomplete(phi, m, False)


def ellipeinc(phi, m):
    return _incomplete(phi, m, True)


@lru_cache(maxsize=128)
def _landens(complement):
    # Descending Landen transformations (DLMF 22.20). The sequence
    # depends on the parameter alone and converges quadratically.
    a, b = 1.0, math.sqrt(complement)
    ratios = []
    while abs(a - b) > 3e-16 * a:
        ratios.append((a - b) / (a + b))
        a, b = (a + b) / 2, math.sqrt(a * b)
    mean = (a + b) / 2
    return (
        math.pi / (2 * mean),
        math.ldexp(mean, len(ratios)),
        tuple(reversed(ratios)),
    )


def jacobi(u, complement):
    """Jacobi functions for parameter 1-complement."""
    if not (0 <= complement <= 1 and math.isfinite(u)):
        return (math.nan,) * 4
    if complement == 1:
        return math.sin(u), math.cos(u), 1.0, float(u)
    if complement == 0:
        t = math.exp(-abs(u))
        cn = 2 * t / (1 + t * t)
        sn = math.tanh(u)
        return sn, cn, cn, math.atan2(sn, cn)
    quarter, factor, ratios = _landens(complement)
    v = math.remainder(u, 2 * quarter)
    turns = round((u - v) / (2 * quarter))
    # Work in the first half of a quarter period. The complementary
    # addition formulas preserve tiny cn and dn near a quarter period.
    t = abs(v)
    reflect = t > quarter / 2
    phi = (quarter - t if reflect else t) * factor
    for ratio in ratios:
        phi = (phi + math.asin(ratio * math.sin(phi))) / 2
    sn, cn = math.sin(phi), math.cos(phi)
    dn = math.hypot(cn, math.sqrt(complement) * sn)
    if reflect:
        sn, cn, dn = (
            cn / dn,
            math.sqrt(complement) * sn / dn,
            math.sqrt(complement) / dn,
        )
        phi = math.atan2(sn, cn)
    sn = math.copysign(sn, v)
    if turns % 2:
        sn, cn = -sn, -cn
    return sn, cn, dn, turns * math.pi + math.copysign(phi, v)


def ellipj(u, m):
    if not 0 <= m <= 1:
        return (math.nan,) * 4
    return jacobi(u, 1 - m)
