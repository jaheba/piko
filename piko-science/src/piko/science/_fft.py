"""Pure Python Fourier transform kernels in unnormalized forward convention."""

import cmath
import math
from functools import lru_cache


def input_scale(values):
    """Choose a binary multiplier to keep extreme FFT intermediates in range."""
    try:
        peak = max(map(abs, values), default=0.0)
    except OverflowError:
        # A complex magnitude can exceed the float range with finite parts.
        return 2.0**-480
    # Leave room for a spectrum product and an unnormalized inverse.
    # Both the multiplier and its square have finite reciprocals.
    if peak > 1e140:
        return 2.0**-480
    if 0 < peak < 1e-140:
        return 2.0**480
    return 1.0


def _twiddles(n):
    angle = -math.tau / n
    return tuple(cmath.rect(1.0, angle * k) for k in range(n // 2))


def _permutation(n):
    # Doubling the length appends a low bit in reversed order.
    order = [0]
    step = n // 2
    while step:
        order.extend([i + step for i in order])
        step //= 2
    return order


# Limit retained memory independently of user-supplied transform sizes.
_small_twiddles = lru_cache(maxsize=15)(_twiddles)
_small_permutation = lru_cache(maxsize=8)(_permutation)


def _radix2(values):
    n = len(values)
    order = _small_permutation(n) if n <= 16384 else _permutation(n)
    out = [values[i] for i in order]
    size = 2
    while size <= n:
        half = size // 2
        factors = _small_twiddles(size) if size <= 16384 else _twiddles(size)
        for start in range(0, n, size):
            i = start
            for factor in factors:
                left = out[i]
                right = factor * out[i + half]
                out[i] = left + right
                out[i + half] = left - right
                i += 1
        size *= 2
    return out


def _chirp(n):
    # Reduce k² modulo 2n before converting to float to retain phase accuracy.
    size = 1 << (2 * n - 2).bit_length()
    phase = tuple(
        cmath.rect(1.0, -math.pi * (k * k % (2 * n)) / n) for k in range(n)
    )
    kernel = [z.conjugate() for z in phase]
    padded = kernel + [0j] * (size - 2 * n + 1) + kernel[:0:-1]
    return phase, _radix2(padded)


_small_chirp = lru_cache(maxsize=8)(_chirp)


def chirp_convolution(values, before, kernel, after):
    """Apply a prepared chirp convolution and return the desired prefix."""
    size = len(kernel)
    padded = [v * p for v, p in zip(values, before, strict=True)] + [0j] * (
        size - len(values)
    )
    spectrum = _radix2(padded)
    convolved = _radix2(
        [(a * b).conjugate() for a, b in zip(spectrum, kernel, strict=True)]
    )
    return [
        v.conjugate() * p / size
        for v, p in zip(convolved, after, strict=False)
    ]


def _bluestein(values):
    # Rewrite a prime-length transform as a zero-padded chirp convolution.
    n = len(values)
    phase, kernel = _small_chirp(n) if n <= 4096 else _chirp(n)
    return chirp_convolution(values, phase, kernel, phase)


def _roots(n):
    return tuple(cmath.rect(1, -math.tau * k / n) for k in range(n))


_small_roots = lru_cache(maxsize=16)(_roots)


_SIN_THIRD = -1j * math.sqrt(3) / 2
_C1, _C2 = math.cos(math.tau / 5), math.cos(2 * math.tau / 5)
_S1, _S2 = -1j * math.sin(math.tau / 5), -1j * math.sin(2 * math.tau / 5)


def _thirds(a, b, c):
    pair = b + c
    center = a - 0.5 * pair
    delta = _SIN_THIRD * (b - c)
    return complex(a + pair), center + delta, center - delta


def _fifths(a, b, c, d, e):
    # Pair coefficients with conjugate phases. The same sums and
    # differences serve both output bins in each pair.
    u, v = b + e, c + d
    x, y = b - e, c - d
    t = a + _C1 * u + _C2 * v
    r = a + _C2 * u + _C1 * v
    s = _S1 * x + _S2 * y
    q = _S2 * x - _S1 * y
    return complex(a + u + v), t + s, r + q, r - q, t - s


@lru_cache(maxsize=6)
def _fourier_rows(n):
    roots = _small_roots(n)
    return tuple(tuple(roots[k * j % n] for j in range(n)) for k in range(n))


def _combine(parts, length, roots):
    # One short DFT per group, with each input twiddled only once.
    n = len(roots)
    radix = len(parts)
    out = [0j] * n
    if radix == 3:
        a, b, c = parts
        for k in range(length):
            out[k], out[k + length], out[k + 2 * length] = _thirds(
                a[k], b[k] * roots[k], c[k] * roots[2 * k]
            )
    elif radix == 5:
        a, b, c, d, e = parts
        for k in range(length):
            out[k::length] = _fifths(
                a[k],
                b[k] * roots[k],
                c[k] * roots[2 * k],
                d[k] * roots[3 * k],
                e[k] * roots[4 * k],
            )
    else:
        matrix = _fourier_rows(radix)
        for k in range(length):
            row = [part[k] * roots[j * k] for j, part in enumerate(parts)]
            out[k::length] = [math.sumprod(row, weights) for weights in matrix]
    return out


def forward(values):
    """Compute a nonempty complex DFT, with no quadratic large-prime path."""
    n = len(values)
    if n == 1:
        return [complex(values[0])]
    if not n & (n - 1):
        return _radix2(values)
    if n == 3:
        return list(_thirds(*values))
    if n == 5:
        return list(_fifths(*values))
    if n in (7, 11, 13, 17, 19):
        return [math.sumprod(values, weights) for weights in _fourier_rows(n)]
    for radix in (3, 5, 7, 11, 2):
        if n % radix == 0:
            # Decimation in time. Reuse each small transform at all output
            # frequencies sharing the same index modulo the sublength.
            length = n // radix
            parts = [forward(values[j::radix]) for j in range(radix)]
            if radix == 2:
                even, odd = parts
                factors = _small_twiddles(n) if n <= 16384 else _twiddles(n)
                product = [a * b for a, b in zip(odd, factors)]
                return [a + b for a, b in zip(even, product)] + [
                    a - b for a, b in zip(even, product)
                ]
            roots = _small_roots(n) if n <= 4096 else _roots(n)
            return _combine(parts, length, roots)
    return _bluestein(values)


def inverse(values):
    """Unnormalized inverse DFT by reversing the frequency indices."""
    # The inverse uses forward bins 0, n-1, ..., 1. Reorder the private
    # output in place to avoid two conjugated copies of the signal.
    out = forward(values)
    out.reverse()
    out.insert(0, out.pop())
    return out


def real_forward(values):
    """Use one half-size complex transform for even-length real data."""
    n = len(values)
    if n % 2:
        out = forward(values)[: n // 2 + 1]
        out[0] = complex(out[0].real)
        return out
    packed = forward(
        [complex(a, b) for a, b in zip(values[::2], values[1::2])]
    )
    factors = _small_twiddles(n) if n <= 16384 else _twiddles(n)
    out = [complex(packed[0].real + packed[0].imag)]
    for k in range(1, n // 2):
        a, b = packed[k], packed[-k].conjugate()
        out.append(0.5 * ((a + b) - 1j * factors[k] * (a - b)))
    out.append(complex(packed[0].real - packed[0].imag))
    return out


def real_inverse(values, n):
    """Recover real samples from a one-sided spectrum without normalization."""
    if n % 2:
        full = [complex(values[0].real), *values[1:]]
        full.extend(v.conjugate() for v in values[:0:-1])
        return [z.real for z in inverse(full)]
    factors = _small_twiddles(n) if n <= 16384 else _twiddles(n)
    first, last = values[0].real, values[-1].real
    packed = [complex(first + last, first - last)]
    for k in range(1, n // 2):
        a, b = values[k], values[-1 - k].conjugate()
        packed.append((a + b) + 1j * factors[k].conjugate() * (a - b))
    return [v for z in inverse(packed) for v in (z.real, z.imag)]
