"""Elliptic lowpass prototypes from Jacobi functions."""

import math
import operator

from piko.science._carlson import rf
from piko.science._elliptic import ellipk, ellipkm1, jacobi
from piko.science.signal._zpk import gain_ratio

from piko import np


def ripple(rp, rs):
    if rp is None or rs is None or not 0 < rp < rs or not math.isfinite(rs):
        raise ValueError("Expected 0 < passband ripple < stopband attenuation")
    try:
        eps2 = math.expm1(rp * (math.log(10) / 10))
        m1 = eps2 / math.expm1(rs * (math.log(10) / 10))
    except OverflowError as exc:
        raise ValueError(
            "Attenuation outside the representable range"
        ) from exc
    if not 0 < m1 < 1:
        raise ValueError("Unrepresentable ripple ratio")
    return eps2, m1


def _degree(ratio):
    # Invert the ratio K'(m)/K(m) using the theta constants (DLMF
    # 20.9). Switch to the complementary nome so q never exceeds exp(-pi).
    q = math.exp(-math.pi * max(ratio, 1 / ratio))
    even = 1 + 2 * (q + q**4 + q**9 + q**16)
    odd = 1 + q**2 + q**6 + q**12
    parameter = 16 * q * (odd / even) ** 4
    if not parameter:
        raise ValueError("Filter specification outside double precision")
    if ratio < 1:
        return 1 - parameter, parameter
    return parameter, 1 - parameter


def prototype(order, rp, rs):
    n = operator.index(order)
    if n < 0:
        raise ValueError("Filter order must be nonnegative")
    eps2, m1 = ripple(rp, rs)
    dc = 1.0 if n % 2 else 1 / math.sqrt(1 + eps2)
    if not n:
        return [], [], dc
    if n == 1:
        scale = 1 / math.sqrt(eps2)
        return [], [complex(-scale)], scale

    k1 = ellipk(m1)
    m, mc = _degree(ellipkm1(m1) / (n * k1))
    quarter = ellipkm1(mc)
    # F(atan(1/epsilon),1-m1) in Carlson form avoids rounding the
    # amplitude to pi/2. Evaluate the imaginary shift via real Jacobi
    # functions of the complementary parameter.
    v = quarter * rf(eps2, eps2 + m1, eps2 + 1) / (n * k1)
    sv, cv, dv, _ = jacobi(v, m)
    zeros, poles = [], []
    for j in range(1 - n % 2, n, 2):
        sn, cn, dn, _ = jacobi(quarter * j / n, mc)
        if j:
            zeros.append(1j / (math.sqrt(m) * sn))
        denominator = cv * cv + m * (sn * sv) ** 2
        poles.append(-complex(cn * dn * sv * cv, sn * dv) / denominator)
    zeros += [v.conjugate() for v in zeros]
    poles += [v.conjugate() for v in poles if v.imag]
    gain = gain_ratio(dc, (-x for x in poles), (-x for x in zeros))
    return zeros, poles, gain


def ellipap(N, rp, rs, *, xp=None, device=None):
    """Return a normalized elliptic lowpass prototype."""
    if xp is not None or device is not None:
        raise NotImplementedError("Only the default backend is supported")
    z, p, k = prototype(N, rp, rs)
    # The first-order prototype exposes its lone pole as a scalar array.
    return (
        np.array(z, dtype="complex128"),
        np.array(p[0] if N == 1 else p, dtype="complex128"),
        k,
    )
