"""Minimum-order IIR design from passband and stopband specifications."""

import math

from piko.science._axis import real_array
from piko.science._elliptic import ellipk, ellipkm1
from piko.science.signal._design import iirfilter
from piko.science.signal._ellip import ripple

from piko import np


def _edges(values, rate):
    data = real_array(values)
    if data.ndim > 1 or data.size not in (1, 2):
        raise ValueError("Expected one or two band edges")
    edges = list(map(float, data._flat()))
    if not all(v > 0 and math.isfinite(v) for v in edges):
        raise ValueError("Band edges must be positive and finite")
    if len(edges) == 2 and edges[1] <= edges[0]:
        raise ValueError("Band edges must increase")
    if rate is None:
        return edges
    if not (math.isfinite(rate) and edges[-1] < rate / 2):
        raise ValueError("Digital band edges must lie below Nyquist")
    return [math.tan(math.pi * (v / rate)) for v in edges]


def _normalize(passband, stopband):
    if len(passband) != len(stopband):
        raise ValueError("wp and ws must have matching lengths")
    if len(passband) == 1:
        a, b = passband[0], stopband[0]
        if a < b:
            return "low", b / a
        if b < a:
            return "high", a / b
        raise ValueError("Passband and stopband must be distinct")

    a, b = passband
    c, d = stopband
    if c < a < b < d:
        return "band", min(a * (b / c) - c, d - b * (a / d)) / (b - a)
    if a < c < d < b:
        # The limiting normalized stopband edges are balanced at
        # a*b=c*d. Move just the less restrictive passband edge inward,
        # solving the two monotone branches without a numerical search.
        a = max(a, c * (d / b))
        b = min(b, d * (c / a))
        passband[:] = [a, b]
        return "stop", (b - a) / (d - c)
    raise ValueError("One band must lie strictly inside the other")


def _order(family, wp, ws, gpass, gstop, analog, fs):
    if analog and fs is not None:
        raise ValueError("Analog filters do not accept a sampling frequency")
    rate = None if analog else (2.0 if fs is None else float(fs))
    edges = _edges(wp, rate)
    kind, natural = _normalize(edges, _edges(ws, rate))
    if natural <= 1 or not math.isfinite(natural):
        raise ValueError("Transition width is outside double precision")
    eps2, m1 = ripple(gpass, gstop)
    if family == "butter":
        n = math.ceil(-0.5 * math.log(m1) / math.log(natural))
        shift = math.exp(-0.5 * math.log(eps2) / n)
    elif family in ("cheby1", "cheby2"):
        target = math.acosh(1 / math.sqrt(m1))
        n = math.ceil(target / math.acosh(natural))
        shift = math.cosh(target / n) if family == "cheby2" else 1.0
    else:
        m = (1 / natural) ** 2
        n = math.ceil(ellipk(m) * ellipkm1(m1) / (ellipkm1(m) * ellipk(m1)))
        shift = 1.0

    if kind in ("high", "stop"):
        shift = 1 / shift
    if len(edges) == 1:
        edges[0] *= shift
    elif shift != 1.0:
        low, high = edges
        radius = (high - low) * (shift / 2)
        top = math.hypot(radius, math.sqrt(low) * math.sqrt(high)) + radius
        edges = [low * (high / top), top]
    if rate is not None:
        edges = [(math.atan(v) / math.pi) * rate for v in edges]
    return n, edges[0] if len(edges) == 1 else np.array(edges), kind


def buttord(wp, ws, gpass, gstop, analog=False, fs=None):
    """Return the minimum Butterworth order and half-power frequencies."""
    return _order("butter", wp, ws, gpass, gstop, analog, fs)[:2]


def cheb1ord(wp, ws, gpass, gstop, analog=False, fs=None):
    """Return the minimum type I order and passband edges."""
    return _order("cheby1", wp, ws, gpass, gstop, analog, fs)[:2]


def cheb2ord(wp, ws, gpass, gstop, analog=False, fs=None):
    """Return the minimum type II order and critical stopband edges."""
    return _order("cheby2", wp, ws, gpass, gstop, analog, fs)[:2]


def ellipord(wp, ws, gpass, gstop, analog=False, fs=None):
    """Return the minimum elliptic order and passband edges."""
    return _order("ellip", wp, ws, gpass, gstop, analog, fs)[:2]


def iirdesign(
    wp, ws, gpass, gstop, analog=False, ftype="ellip", output="ba", fs=None
):
    """Choose the order and design a filter from loss limits in dB."""
    family = ftype.lower()
    if family not in ("butter", "cheby1", "cheby2", "ellip"):
        raise ValueError("Expected butter, cheby1, cheby2 or ellip")
    n, wn, kind = _order(family, wp, ws, gpass, gstop, analog, fs)
    return iirfilter(n, wn, gpass, gstop, kind, analog, family, output, fs)
