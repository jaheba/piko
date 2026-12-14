"""Cosine and sine transforms reduced to real FFTs."""

import cmath
import math
from functools import lru_cache

from piko.science._fft import forward, real_forward, real_inverse

_ROOT_TWO = math.sqrt(2)


def _phases(n, packed=False):
    step = -math.pi / (n if packed else 2 * n)
    count = n // 2 if packed else n // 2 + 1
    return tuple(cmath.rect(1.0, step * k) for k in range(count))


_small_phases = lru_cache(maxsize=16)(_phases)


def _second(x, phases):
    # Fold odd samples in reverse order. A half-sample phase shift
    # then yields both halves of the DCT from one length-n real FFT.
    n = len(x)
    spectrum = real_forward(x[::2] + x[1::2][::-1])
    rotated = [v * w for v, w in zip(spectrum, phases)]
    out = [2 * v.real for v in rotated]
    out.extend(-2 * v.imag for v in rotated[(n - 1) // 2 : 0 : -1])
    return out


def _third(x, phases):
    n = len(x)
    spectrum = [complex(x[0])]
    spectrum.extend(
        complex(x[k], -x[-k]) * phases[k].conjugate()
        for k in range(1, n // 2 + 1)
    )
    folded = real_inverse(spectrum, n)
    out = [0.0] * n
    out[::2] = folded[: (n + 1) // 2]
    out[1::2] = folded[: (n + 1) // 2 - 1 : -1]
    return out


def _first(x, sine, orthogonal):
    if sine:
        extension = [0.0, *x, 0.0]
        extension.extend(-v for v in reversed(x))
        return [-v.imag for v in real_forward(extension)[1:-1]]
    if orthogonal:
        x[0] *= _ROOT_TWO
        x[-1] *= _ROOT_TWO
    out = [v.real for v in real_forward(x + x[-2:0:-1])]
    if orthogonal:
        out[0] /= _ROOT_TWO
        out[-1] /= _ROOT_TWO
    return out


def _fourth(x, phases, offset):
    # Pair sample 2j with n-1-2j. At even frequencies they multiply
    # cosine and sine of the same angle. The reflected odd frequencies
    # are the negative imaginary part of the very same transform.
    packed = [complex(a, b) * w for a, b, w in zip(x[::2], x[::-2], phases)]
    rotated = [v * w * offset for v, w in zip(forward(packed), phases)]
    out = [0.0] * (2 * len(rotated))
    out[::2] = [v.real for v in rotated]
    out[::-2] = [-v.imag for v in rotated]
    return out


def _alternate(x):
    for i in range(1, len(x), 2):
        x[i] = -x[i]


def kernel(n, kind, sine, orthogonal):
    """Prepare reusable phases for all rows along one transform axis."""
    if kind == 1:
        return lambda x: _first(x, sine, orthogonal)
    if kind == 4 and not n % 2:
        phases = _small_phases(n, True) if n <= 8192 else _phases(n, True)
        offset = cmath.rect(2.0, -math.pi / (4 * n))

        def fourth(x):
            if sine:
                _alternate(x)
            out = _fourth(x, phases, offset)
            if sine:
                out.reverse()
            return out

        return fourth
    size = 2 * n if kind == 4 else n
    phases = _small_phases(size) if size <= 8192 else _phases(size)

    def apply(x):
        # Alternating signs on input and reversing output converts
        # DCT-II and IV to sine transforms. Type III is the transpose.
        if kind == 3:
            if sine:
                x.reverse()
            if orthogonal:
                x[0] *= _ROOT_TWO
            out = _third(x, phases)
            if sine:
                _alternate(out)
            return out
        if sine:
            _alternate(x)
        if kind == 4:
            # The odd bins of a zero-padded DCT-II have half-bin spacing.
            out = _second(x + [0.0] * n, phases)[1::2]
        else:
            out = _second(x, phases)
            if orthogonal:
                out[0] /= _ROOT_TWO
        if sine:
            out.reverse()
        return out

    return apply
