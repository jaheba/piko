"""Interchange single-system coefficients, roots and second-order sections."""

import cmath
from itertools import batched

from piko.science._axis import numeric_array
from piko.science.signal._zpk import roots

from piko import np


def _polynomial(values):
    out = [1.0]
    for root in values:
        out.append(0.0)
        for i in range(len(out) - 1, 0, -1):
            out[i] -= root * out[i - 1]
    if all(abs(x.imag) <= 1e-14 * abs(x) for x in out):
        return [v.real for v in out]
    return out


def coefficients(z, p, k, *, real=False):
    b, a = _polynomial(z), _polynomial(p)
    if real:
        # Design prototypes have conjugate roots by construction.
        return np.array([k * v.real for v in b]), np.array([v.real for v in a])
    return np.array([k * v for v in b]), np.array(a)


def zpk2tf(z, p, k):
    """Expand a vector of zeros and poles into two coefficient vectors."""
    return coefficients(roots(z), roots(p), k)


def _collapse(values):
    # Store only one representative of each conjugate pair. Averaging the
    # pair makes real coefficients independent of which root came first.
    positive, negative, real = [], [], []
    for v in values:
        if abs(v.imag) <= 2.3e-14 * abs(v):
            real.append(v.real)
        elif v.imag > 0:
            positive.append(v)
        else:
            negative.append(v.conjugate())
    pairs = []
    error = "Expected complex roots in conjugate pairs"
    if len(negative) != len(positive):
        raise ValueError(error)
    for v in positive:
        u = min(negative, key=lambda x: abs(x - v))
        if abs(u - v) > 2.3e-14 * abs(v):
            raise ValueError(error)
        negative.remove(u)
        pairs.append((u + v) / 2)
    return sorted(pairs, key=lambda v: (v.real, v.imag)) + sorted(real)


def _triple(values, minimal):
    if len(values) == 2:
        x, y = values
        return [1.0, -(x + y).real, (x * y).real]
    if values:
        return (
            [0.0, 1.0, -values[0].real]
            if minimal
            else [1.0, -values[0].real, 0.0]
        )
    return [0.0, 0.0, 1.0] if minimal else [1.0, 0.0, 0.0]


def _pick_zeros(zeros, p, first_order, reserve):
    if not zeros:
        return []
    real = [x for x in zeros if not x.imag]
    if first_order:
        if not real:
            return []
        chosen = min(real, key=lambda x: abs(x - p))
        zeros.remove(chosen)
        return [chosen]
    # An odd-order section still needs its lone real zero. A minimal
    # section may instead have fewer zeros than poles.
    choices = zeros
    if reserve and len(real) == 1 and len(zeros) > 1:
        choices = [x for x in zeros if x.imag]
    z = min(choices, key=lambda x: abs(x - p))
    zeros.remove(z)
    if z.imag:
        return [z, z.conjugate()]
    real.remove(z)
    if not real:
        return [z]
    w = min(real, key=lambda x: abs(x - p))
    zeros.remove(w)
    return [z, w]


def cascade(z, p, k, pairing, analog):
    if pairing is None:
        pairing = "minimal" if analog else "nearest"
    if pairing not in ("nearest", "keep_odd", "minimal"):
        raise ValueError("Invalid section pairing")
    minimal = pairing == "minimal"
    if analog and not minimal:
        raise ValueError("Analog sections require minimal pairing")
    if k.imag:
        raise ValueError("A real filter gain is required")
    if not z and not p:
        row = _triple([], analog)
        return np.array([[*(v * k.real for v in row), *row]])
    if minimal:
        if len(p) < len(z):
            raise ValueError(
                "Minimal pairing requires a proper transfer function"
            )
    else:
        n = max(len(p), len(z))
        if pairing == "nearest":
            n += n % 2
        p = p + [0.0] * (n - len(p))
        z = z + [0.0] * (n - len(z))

    def proximity(x):
        return abs(x.real) if analog else abs(1 - abs(x))

    zeros, poles = _collapse(z), _collapse(p)
    sections = []
    # Handle poles nearest instability first, storing their sections last.
    while poles:
        x = min(poles, key=proximity)
        poles.remove(x)
        real = [v for v in poles if not v.imag]
        if x.imag:
            pair = [x, x.conjugate()]
        elif real:
            y = min(real, key=proximity)
            poles.remove(y)
            pair = [x, y]
        else:
            pair = [x]
        reserve = bool(len(real) % 2 and x.imag)
        numerator = _pick_zeros(zeros, x, len(pair) == 1, reserve)
        sections.append(_triple(numerator, minimal) + _triple(pair, minimal))
    if zeros:
        raise ValueError("Could not pair all zeros into sections")
    sections.reverse()
    for i in range(3):
        sections[0][i] *= k.real
    return np.array(sections)


def zpk2sos(z, p, k, pairing=None, *, analog=False):
    """Pair poles with nearby zeros in a real second-order cascade."""
    return cascade(roots(z), roots(p), k, pairing, analog)


def _rows(sos):
    data = numeric_array(sos)
    if data.ndim != 2 or data.shape[1] != 6 or not data.size:
        raise ValueError("Expected a nonempty matrix with six columns")
    for row in batched(data._flat(), 6):
        if not any(row[3:]):
            raise ValueError("Expected a nonzero denominator")
        yield row[:3], row[3:]


def _multiply(poly, factor):
    result = [0.0] * (len(poly) + 2)
    a, b, c = factor
    for i, value in enumerate(poly):
        result[i] += a * value
        result[i + 1] += b * value
        result[i + 2] += c * value
    start = next((i for i, x in enumerate(result) if x), len(result) - 1)
    return result[start:]


def sos2tf(sos):
    """Multiply second-order sections to recover coefficient vectors."""
    b, a = [1.0], [1.0]
    for top, bottom in _rows(sos):
        b = _multiply(b, top)
        a = _multiply(a, bottom)
    return np.array(b), np.array(a)


def _quadratic(triple):
    a, b, c = triple
    if not a:
        if not b:
            return 0j, 0j, c
        return -c / b, 0j, b
    scale = max(map(abs, triple))
    x, y, z = a / scale, b / scale, c / scale
    delta = cmath.sqrt(y * y - 4 * x * z)
    u, v = -y + delta, -y - delta
    if abs(u) < abs(v):
        u = v
    if not u:
        return 0j, 0j, a
    return u / (2 * x), 2 * z / u, a


def sos2zpk(sos):
    """Recover two zeros and poles per section, padding with origin roots."""
    zeros, poles, gain = [], [], 1.0
    for top, bottom in _rows(sos):
        u, v, m = _quadratic(top)
        x, y, n = _quadratic(bottom)
        zeros.extend((u, v))
        poles.extend((x, y))
        gain *= m / n
    return (
        np.array(zeros, dtype="complex128"),
        np.array(poles, dtype="complex128"),
        gain,
    )
