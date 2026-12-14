"""Windowed-sinc design for linear phase finite impulse response filters."""

import math
import operator
from itertools import batched, pairwise

from piko.science._axis import floats, real_array
from piko.science.signal.windows import get_window


def kaiser_atten(numtaps, width):
    """Estimate stopband attenuation for a Kaiser window in decibels."""
    return 2.285 * (numtaps - 1) * math.pi * width + 7.95


def kaiser_beta(a):
    """Estimate the Kaiser shape parameter from attenuation in decibels."""
    if a > 50:
        return 0.1102 * (a - 8.7)
    if a > 21:
        return 0.5842 * (a - 21) ** 0.4 + 0.07886 * (a - 21)
    return 0.0


def kaiserord(ripple, width):
    """Estimate the tap count and Kaiser beta for a transition width."""
    ripple = abs(ripple)
    if ripple < 8 or width <= 0:
        raise ValueError(
            "Expected at least 8 dB and a positive transition width"
        )
    size = 1 + (ripple - 7.95) / (2.285 * math.pi * width)
    return math.ceil(size), kaiser_beta(ripple)


def _bands(cutoff, nyquist, pass_zero):
    cutoff = real_array(cutoff)
    if cutoff.ndim > 1 or not cutoff.size:
        raise ValueError("Expected a scalar or vector of cutoff frequencies")
    edges = [v / nyquist for v in cutoff._flat()]
    if not all(0 < v < 1 for v in edges) or any(
        x >= y for x, y in pairwise(edges)
    ):
        raise ValueError(
            "Expected increasing frequencies between zero and Nyquist"
        )
    if pass_zero in ("highpass", "lowpass"):
        if len(edges) != 1:
            raise ValueError("Lowpass and highpass filters require one cutoff")
        pass_zero = pass_zero == "lowpass"
    elif pass_zero in ("bandpass", "bandstop"):
        if len(edges) < 2:
            raise ValueError("Band filters require at least two cutoffs")
        pass_zero = pass_zero == "bandstop"
    elif not isinstance(pass_zero, bool):
        raise ValueError("Unknown pass_zero setting")
    if pass_zero:
        edges.insert(0, 0.0)
    if len(edges) % 2:
        edges.append(1.0)
    return list(batched(edges, 2))


def firwin(
    numtaps,
    cutoff,
    *,
    width=None,
    window="hamming",
    pass_zero=True,
    scale=True,
    fs=None,
):
    """Design a linear-phase FIR filter from alternating pass and stop bands."""
    n = operator.index(numtaps)
    nyquist = 1.0 if fs is None else float(fs) / 2
    if n <= 0 or not math.isfinite(nyquist) or nyquist <= 0:
        raise ValueError("Expected positive tap count and sampling frequency")
    bands = _bands(cutoff, nyquist, pass_zero)
    if n % 2 == 0 and bands[-1][1] == 1.0:
        raise ValueError(
            "An even-length filter must have zero response at Nyquist"
        )
    if width is not None:
        window = ("kaiser", kaiser_beta(kaiser_atten(n, width / nyquist)))
    weights = get_window(window, n, fftbins=False)
    # Integrate each passband analytically, taking the limit at the center.
    center = (n - 1) / 2
    taps = []
    for i, weight in enumerate(weights._flat()):
        angle = math.pi * (i - center)
        if angle:
            value = (
                sum(
                    math.sin(hi * angle) - math.sin(lo * angle)
                    for lo, hi in bands
                )
                / angle
            )
        else:
            value = sum(hi - lo for lo, hi in bands)
        taps.append(weight * value)
    if scale:
        lo, hi = bands[0]
        target = 0.0 if lo == 0 else 1.0 if hi == 1 else (lo + hi) / 2
        gain = sum(
            t * math.cos(math.pi * (i - center) * target)
            for i, t in enumerate(taps)
        )
        taps = [t / gain for t in taps]
    return floats(taps, (n,))
