"""Linear convolution and cross-correlation with algorithm selection."""

import cmath
import math
import operator

from piko.np._array import _result, _view
from piko.science.signal import _conv_fft
from piko.science.signal._conv_direct import _direct, direct
from piko.science.signal._conv_shape import Window, axes_for, inputs


def _range(n, m, mode):
    if mode == "full":
        return 0, n + m - 1
    if mode == "same":
        start = (m - 1) // 2
        return start, start + n
    if mode == "valid":
        return min(n, m) - 1, max(n, m)
    raise ValueError("mode must be 'full', 'same' or 'valid'")


def correlation_lags(in1_len, in2_len, mode="full"):
    """Return displacement indices for a one-dimensional cross-correlation."""
    n, m = operator.index(in1_len), operator.index(in2_len)
    if n < 1 or m < 1:
        raise ValueError("Expected positive sequence lengths")
    start, stop = _range(n, m, mode)
    if mode == "same":
        # SciPy centers the lag vector on the middle full-output index.
        start = (n + m - 1) // 2 - n // 2
        stop = start + n
    lags = list(range(start - m + 1, stop - m + 1))
    return _view(lags, (len(lags),), "int64")


def _frequency(x, y, start, stop, is_complex):
    return _conv_fft.vector(x, y, start, stop, is_complex, True)


def _decision(x, y, dtype, terms):
    if dtype.kind in "biu":
        bound = max(map(abs, x)) * max(map(abs, y)) * terms
        if dtype.kind == "b" or bound > 2**45:
            return "direct"
    else:
        finite = cmath.isfinite if dtype.kind == "c" else math.isfinite
        if not all(map(finite, x)) or not all(map(finite, y)):
            return "direct"
    return "fft"


def _auto(x, y, size, dtype):
    # Compare direct multiply-adds with the actual overlap-add plan.
    # Complex sumprod reaches its crossover sooner than real sumprod.
    m, n = sorted((len(x), len(y)))
    if m < 16:
        return "direct"
    block = _conv_fft._length(n, m, True)
    count = (n + block - m) // (block - m + 1)
    cost = (2 * count + 1) * block * (block.bit_length() - 1)
    work = m * min(n, size)
    if work <= cost * (1.8 if dtype.kind == "c" else 4.5):
        return "direct"
    return _decision(x, y, dtype, m)


def _select(a, b, window, dtype):
    if a.ndim == 1:
        return _auto(list(a._flat()), list(b._flat()), window.size, dtype)
    if dtype.kind == "b" or min(a.size, b.size) <= 9:
        return "direct"
    # Count the padded data, including every transformed dimension.
    bits = sum((v - 1).bit_length() for v in window.full)
    products = min(a.size * b.size, window.size * min(a.size, b.size))
    if products <= (1 << bits) * bits * (2 if dtype.kind == "c" else 5):
        return "direct"
    return _decision(a._flat(), b._flat(), dtype, min(a.size, b.size))


def choose_conv_method(in1, in2, mode="full", measure=False):
    """Estimate whether direct summation or a Fourier transform costs less."""
    if measure:
        raise NotImplementedError("Timing both methods is unsupported")
    a, b, dtype = inputs(in1, in2)
    if not a.size or not b.size:
        raise ValueError("Expected nonempty signals")
    return _select(a, b, Window(a.shape, b.shape, mode), dtype)


def _convolve(
    a,
    b,
    mode,
    method,
    correlation,
    *,
    floating=False,
    axes=None,
    overlap=False,
):
    a, b, dtype = inputs(a, b)
    if not a.size or not b.size:
        if floating:
            return _view([], (0,), "float64")
        raise ValueError("Expected nonempty signals")
    if method not in ("auto", "direct", "fft"):
        raise ValueError("method must be 'direct', 'fft' or 'auto'")
    axes = axes_for(a, b, axes)
    window = Window(a.shape, b.shape, mode, axes if floating else None)
    if a.ndim == 1:
        x, y = list(a._flat()), list(b._flat())
        start = window.start[0]
        stop = start + window.size
        if correlation:
            y = [v.conjugate() for v in reversed(y)]
        if method == "auto":
            method = _auto(x, y, window.size, dtype)
            overlap = True
        if method == "direct" or not axes:
            result = _direct(x, y, start, stop)
        else:
            result = _conv_fft.vector(
                x, y, start, stop, dtype.kind == "c", overlap
            )
            if floating:
                dtype = _conv_fft.fft_dtype(a, b, dtype)
            elif dtype.kind in "biu":
                result = map(round, result)
        return _result(result, window.shape, dtype)
    if method == "auto":
        method = _select(a, b, window, dtype)
        overlap = True
    if correlation:
        b = b[(slice(None, None, -1),) * b.ndim]
        if b.dtype.kind == "c":
            b = _result((v.conjugate() for v in b._flat()), b.shape, b.dtype)
    if method == "direct":
        return direct(a, b, window, dtype)
    values = _conv_fft.array(a, b, axes, window, dtype, overlap)
    data = values._flat()
    if floating and axes:
        dtype = _conv_fft.fft_dtype(a, b, dtype)
    elif dtype.kind in "biu":
        data = map(round, data)
    return _result(data, window.shape, dtype)


def convolve(in1, in2, mode="full", method="auto"):
    """Linearly convolve equal-rank arrays in full, same or valid mode."""
    return _convolve(in1, in2, mode, method, False)


def correlate(in1, in2, mode="full", method="auto"):
    """Cross-correlate arrays, conjugating the second operand."""
    return _convolve(in1, in2, mode, method, True)


def fftconvolve(in1, in2, mode="full", axes=None):
    """Convolve arrays along selected axes using zero-padded transforms."""
    return _convolve(in1, in2, mode, "fft", False, floating=True, axes=axes)


def oaconvolve(in1, in2, mode="full", axes=None):
    """Use overlap-add transforms for inputs of substantially different sizes."""
    return _convolve(
        in1, in2, mode, "fft", False, floating=True, axes=axes, overlap=True
    )
