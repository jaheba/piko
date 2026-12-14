"""Second-order resonators and periodic comb filters."""

import math

from piko import np


def _normalized(w0, Q, fs, xp, device):
    if xp is not None or device is not None:
        raise NotImplementedError("Only the default backend is supported")
    if not (math.isfinite(fs) and fs > 0 and 0 <= w0 <= fs / 2):
        raise ValueError("Frequency must be between zero and Nyquist")
    if not (Q > 0 and math.isfinite(Q)):
        raise ValueError("Expected a finite positive quality factor")
    return w0 / fs


def _resonator(w0, Q, fs, xp, device, peak):
    omega = math.tau * _normalized(w0, Q, fs, xp, device)
    beta = math.tan(omega / (2 * Q))
    gain = 1 / (1 + beta)
    middle = -2 * math.cos(omega) * gain
    if peak:
        b = [beta * gain, 0.0, -beta * gain]
    else:
        b = [gain, middle, gain]
    return np.array(b), np.array([1.0, middle, (1 - beta) * gain])


def iirnotch(w0, Q, fs=2.0, *, xp=None, device=None):
    """Design a notch centered at w0 with quality factor Q."""
    return _resonator(w0, Q, fs, xp, device, False)


def iirpeak(w0, Q, fs=2.0, *, xp=None, device=None):
    """Design a resonant bandpass centered at w0."""
    return _resonator(w0, Q, fs, xp, device, True)


def iircomb(
    w0, Q, ftype="notch", fs=2.0, *, pass_zero=False, xp=None, device=None
):
    """Place periodic notches or peaks at intervals of w0."""
    fraction = _normalized(w0, Q, fs, xp, device)
    if not 0 < fraction < 0.5:
        raise ValueError(
            "Comb frequency must be strictly between zero and Nyquist"
        )
    if ftype not in ("peak", "notch"):
        raise ValueError("Expected 'peak' or 'notch'")
    n = round(1 / fraction)
    if abs(n * fraction - 1) > 1e-14:
        raise ValueError("w0 must divide fs evenly")
    beta = math.tan(math.pi / (2 * Q))
    coeff = (1 - beta) / (1 + beta)
    peak = ftype == "peak"
    gain = (beta if peak else 1.0) / (1 + beta)
    sign = 1 if pass_zero else -1
    b = [gain] + [0.0] * (n - 1) + [sign * gain]
    a = [1.0] + [0.0] * (n - 1) + [(-sign if peak else sign) * coeff]
    return np.array(b), np.array(a)
