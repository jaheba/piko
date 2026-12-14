"""Analog prototypes and IIR filter design."""

import cmath
import math
import operator

from piko.np._array import _view
from piko.science._axis import real_array
from piko.science.signal import _ellip
from piko.science.signal._sections import cascade, coefficients
from piko.science.signal._zpk import gain_ratio, transform

from piko import np


def _prototype(order):
    n = operator.index(order)
    if n < 0:
        raise ValueError("Filter order must be nonnegative")
    # Reflection across the imaginary axis keeps all poles in the left half.
    return [-cmath.rect(1, math.pi * m / (2 * n)) for m in range(1 - n, n, 2)]


def buttap(N, *, xp=None, device=None):
    """Return the zeros, poles and gain of a unit Butterworth prototype."""
    if xp is not None or device is not None:
        raise NotImplementedError("Only the default backend is supported")
    poles = _prototype(N)
    return np.array([]), _view(poles, (len(poles),), "complex128"), 1.0


def _chebyshev(order, db, inverse):
    if db is None or not (db > 0 and math.isfinite(db)):
        raise ValueError(
            "Expected positive finite ripple or attenuation in dB"
        )
    base = _prototype(order)
    n = len(base)
    attenuation = db * (math.log(10) / 20)
    if n == 0:
        return [], [], 1.0 if inverse else math.exp(-attenuation)
    # The Chebyshev poles lie on an ellipse. For type II, invert
    # these poles and introduce zeros at the ripple extrema.
    if attenuation > 350:
        mu = (
            attenuation + math.log(2) if inverse else math.exp(-attenuation)
        ) / n
    else:
        epsilon = math.sqrt(math.expm1(2 * attenuation))
        mu = math.asinh(epsilon if inverse else 1 / epsilon) / n
    if mu > 710 or mu == 0:
        raise ValueError("Attenuation outside the representable range")
    real, imag = math.sinh(mu), math.cosh(mu)
    poles = [complex(p.real * real, p.imag * imag) for p in base]
    if inverse:
        zeros = [-1j / p.imag for p in base if p.imag]
        poles = [1 / p for p in poles]
    else:
        zeros = []
    dc = 1.0 if inverse or n % 2 else math.exp(-attenuation)
    return (
        zeros,
        poles,
        gain_ratio(dc, (-x for x in poles), (-x for x in zeros)),
    )


def _arrays(z, p, k, complex_zeros):
    return (
        np.array(z, dtype="complex128" if complex_zeros else "float64"),
        np.array(p, dtype="complex128"),
        k,
    )


def cheb1ap(N, rp, *, xp=None, device=None):
    """Return a type I prototype with rp dB of passband ripple."""
    if xp is not None or device is not None:
        raise NotImplementedError("Only the default backend is supported")
    return _arrays(*_chebyshev(N, rp, False), False)


def cheb2ap(N, rs, *, xp=None, device=None):
    """Return a type II prototype with rs dB of stopband attenuation."""
    if xp is not None or device is not None:
        raise NotImplementedError("Only the default backend is supported")
    return _arrays(*_chebyshev(N, rs, True), True)


def _frequencies(Wn, btype, analog, fs):
    kind = btype.lower()
    if kind in ("low", "lowpass", "high", "highpass"):
        count = 1
        high = kind.startswith("high")
    elif kind in ("band", "bandpass", "bandstop", "stop"):
        count = 2
        high = kind.endswith("stop")
    else:
        raise ValueError("Unknown filter type")
    frequencies = real_array(Wn)
    if frequencies.ndim > 1 or frequencies.size != count:
        raise ValueError(f"Expected {count} critical frequencies")
    cutoffs = tuple(map(float, frequencies._flat()))
    if not all(math.isfinite(v) and v > 0 for v in cutoffs):
        raise ValueError("Expected finite positive frequencies")
    if count == 2 and cutoffs[0] >= cutoffs[1]:
        raise ValueError("Critical frequencies must be increasing")
    if analog:
        if fs is not None:
            raise ValueError(
                "Analog filters do not accept a sampling frequency"
            )
    else:
        rate = 2.0 if fs is None else float(fs)
        if not math.isfinite(rate) or cutoffs[-1] >= rate / 2:
            raise ValueError(
                "Digital frequencies must be below half the sampling frequency"
            )
        cutoffs = tuple(math.tan(math.pi * (v / rate)) for v in cutoffs)
    if count == 1:
        return cutoffs[0], None, high
    low, top = cutoffs
    return math.sqrt(low) * math.sqrt(top), top - low, high


def iirfilter(
    N,
    Wn,
    rp=None,
    rs=None,
    btype="band",
    analog=False,
    ftype="butter",
    output="ba",
    fs=None,
):
    """Design an IIR filter of given order."""
    center, width, high = _frequencies(Wn, btype, analog, fs)
    if (rp is not None and rp < 0) or (rs is not None and rs < 0):
        raise ValueError("Ripple and attenuation must be nonnegative")
    family = ftype.lower()
    if family in ("butter", "butterworth"):
        z, p, k = [], _prototype(N), 1.0
    elif family in ("cheby1", "chebyshev1", "chebyshevi"):
        z, p, k = _chebyshev(N, rp, False)
    elif family in ("cheby2", "chebyshev2", "chebyshevii"):
        z, p, k = _chebyshev(N, rs, True)
    elif family in ("ellip", "elliptic", "cauer"):
        z, p, k = _ellip.prototype(N, rp, rs)
    else:
        raise ValueError("Expected butter, cheby1, cheby2 or ellip")
    z, p, k = transform(z, p, k, center, width, high, not analog)
    output = output.lower()
    if output == "ba":
        return coefficients(z, p, k, real=True)
    if output == "zpk":
        return _arrays(
            z,
            p,
            k,
            width is not None
            or family
            not in (
                "butter",
                "butterworth",
                "cheby1",
                "chebyshev1",
                "chebyshevi",
            ),
        )
    if output == "sos":
        return cascade(z, p, k, None, analog)
    raise ValueError("output must be 'ba', 'zpk' or 'sos'")


def butter(N, Wn, btype="low", analog=False, output="ba", fs=None):
    """Design a Butterworth filter in coefficient, root or section form."""
    return iirfilter(N, Wn, btype=btype, analog=analog, output=output, fs=fs)


def cheby1(N, rp, Wn, btype="low", analog=False, output="ba", fs=None):
    """Design a Chebyshev type I filter with rp dB of passband ripple."""
    return iirfilter(
        N,
        Wn,
        rp=rp,
        btype=btype,
        analog=analog,
        ftype="cheby1",
        output=output,
        fs=fs,
    )


def cheby2(N, rs, Wn, btype="low", analog=False, output="ba", fs=None):
    """Design a Chebyshev type II filter with rs dB of stopband attenuation."""
    return iirfilter(
        N,
        Wn,
        rs=rs,
        btype=btype,
        analog=analog,
        ftype="cheby2",
        output=output,
        fs=fs,
    )


def ellip(N, rp, rs, Wn, btype="low", analog=False, output="ba", fs=None):
    """Design an elliptic filter with passband and stopband ripple in dB."""
    return iirfilter(
        N,
        Wn,
        rp=rp,
        rs=rs,
        btype=btype,
        analog=analog,
        ftype="ellip",
        output=output,
        fs=fs,
    )
