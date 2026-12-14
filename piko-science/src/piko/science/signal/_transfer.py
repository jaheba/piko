"""Transfer function normalization and polynomial roots."""

import cmath
import warnings

from piko.science.signal._response import _vector
from piko.science.signal._sections import cascade

from piko import np


class BadCoefficients(UserWarning):
    """Warn that leading numerator coefficients have negligible magnitude."""


def _normalized(b, a):
    a, b = _vector(a), _vector(b)
    if not b or not any(a):
        raise ValueError("Expected a numerator and a nonzero denominator")
    if not all(map(cmath.isfinite, a)) or not all(map(cmath.isfinite, b)):
        raise ValueError("Expected finite coefficients")
    start = next(i for i, v in enumerate(a) if v)
    scale = a[start]
    a = [v / scale for v in a[start:]]
    b = [v / scale for v in b]
    if abs(b[0]) <= 1e-14:
        warnings.warn(
            "Badly conditioned numerator coefficients",
            BadCoefficients,
            stacklevel=3,
        )
        start = next(
            (i for i, v in enumerate(b) if abs(v) > 1e-14), len(b) - 1
        )
        b = b[start:]
    return b, a


def normalize(b, a):
    """Normalize coefficient vectors by the first nonzero denominator entry."""
    b, a = _normalized(b, a)
    return np.array(b), np.array(a)


def polynomial_roots(coeffs):
    # Isolate origin roots exactly before constructing the companion.
    first = next((i for i, v in enumerate(coeffs) if v), len(coeffs))
    if first == len(coeffs):
        return []
    last = len(coeffs)
    while not coeffs[last - 1]:
        last -= 1
    values = coeffs[first:last]
    zeros = [0.0] * (len(coeffs) - last)
    if len(values) == 1:
        return zeros
    if len(values) == 2:
        return [-values[1] / values[0], *zeros]
    from piko.science.linalg import companion, eigvals

    roots = eigvals(companion(values)).tolist()
    if all(not x.imag for x in roots):
        roots = [x.real for x in roots]
    return roots + zeros


def tf2zpk(b, a):
    """Recover polynomial zeros, poles and gain from coefficient vectors."""
    b, a = _normalized(b, a)
    return np.array(polynomial_roots(b)), np.array(polynomial_roots(a)), b[0]


def tf2sos(b, a, pairing=None, *, analog=False):
    """Convert a single transfer function to real second-order sections."""
    b, a = _normalized(b, a)
    return cascade(
        polynomial_roots(b), polynomial_roots(a), b[0], pairing, analog
    )
