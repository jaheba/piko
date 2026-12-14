"""Structured matrices and products from their defining rows and columns."""

import math
import sys
from itertools import repeat

from piko.np._array import _axis_index, _broadcast_shape, _result
from piko.np._dtype import _promote
from piko.science._axis import Vectors, broadcast_view, numeric_array
from piko.science._fft import forward, inverse, real_forward, real_inverse
from piko.science.linalg._matrix import (
    LinAlgError,
    array,
    checked,
    columns,
    dtype,
    solution,
)


def _vector(x, check_finite=False):
    a = checked(x, check_finite)
    if a.ndim != 1:
        raise ValueError("Expected a defining vector")
    return a


def _definition(c, r, check_finite=False):
    a = _vector(c, check_finite)
    col = list(a._flat())
    if r is None:
        return col, [v.conjugate() for v in col], a.dtype
    b = _vector(r, check_finite)
    return col, list(b._flat()), _promote(a.dtype, b.dtype)


def _windows(data, m, n, target, *, reverse=False):
    # Successive matrix rows are consecutive slices of the shared sequence.
    starts = reversed(range(m)) if reverse else range(m)
    return array((data[i : i + n] for i in starts), (m, n), target)


def toeplitz(c, r=None):
    """Build a constant-diagonal matrix from its first column and first row."""
    col, row, target = _definition(c, r)
    m, n = len(col), len(row)
    data = col[::-1] + row[1:]
    return _windows(data, m, n, target, reverse=True)


def hankel(c, r=None):
    """Build a constant-antidiagonal matrix from its first column and last row."""
    a = numeric_array(c)
    col = list(a._flat())
    if r is None:
        row = [0] * len(col)
        target = a.dtype
    else:
        b = numeric_array(r)
        row = list(b._flat())
        target = _promote(a.dtype, b.dtype)
    return _windows(col + row[1:], len(col), len(row), target)


def circulant(c):
    """Construct a square circulant matrix from its first column."""
    a = _vector(c)
    col = list(a._flat())
    n = len(col)
    data = col[::-1] + col[:0:-1]
    return _windows(data, n, n, a.dtype, reverse=True)


def _system(c_or_cr, x, check_finite):
    c, r = c_or_cr if isinstance(c_or_cr, tuple) else (c_or_cr, None)
    col, row, target = _definition(c, r, check_finite)
    a, cols = columns(x, len(row), check_finite)
    complex_data = target in ("complex64", "complex128") or a.dtype.kind == "c"
    return col, row, a, cols, "complex128" if complex_data else "float64"


def matmul_toeplitz(c_or_cr, x, check_finite=False, workers=None):
    """Multiply a rectangular Toeplitz matrix by one or more columns."""
    if workers not in (None, 1):
        raise NotImplementedError("Expected a single worker")
    col, row, a, cols, target = _system(c_or_cr, x, check_finite)
    m, n = len(col), len(row)
    # Estimate direct work against the padded FFT, including the jump
    # at each power of two. Real dot products use a faster sumprod path.
    bits = max(0, m + n - 2).bit_length()
    size = 1 << bits
    real = target == "float64"
    cost = (14 if real else 4) * max(bits, 1) * size
    if len(cols) > 1:
        cost *= 0.75
    if m * n <= cost:
        data = col[::-1] + row[1:]
        outputs = [
            [math.sumprod(data[i : i + n], v) for i in range(m - 1, -1, -1)]
            for v in cols
        ]
    else:
        # Embed in a circulant large enough that wraparound does not
        # reach the requested first m samples. Reuse its transform.
        padded = col + [0.0] * (size - m - n + 1) + row[:0:-1]
        transform = real_forward if real else forward
        spectrum = transform(padded)
        outputs = []
        for v in cols:
            values = transform(v + [0.0] * (size - n))
            product = [x * y for x, y in zip(spectrum, values)]
            result = real_inverse(product, size) if real else inverse(product)
            outputs.append([v / size for v in result[:m]])
    if a.ndim == 1:
        return _result(outputs[0], (m,), target)
    return array(zip(*outputs), (m, a.shape[1]), target)


def solve_toeplitz(c_or_cr, b, check_finite=True):
    """Solve a Toeplitz system by Levinson bordering with linear workspace."""
    col, row, a, cols, target = _system(c_or_cr, b, check_finite)
    n = len(col)
    if n != len(row):
        raise ValueError("Toeplitz solves require a square matrix")
    if n == 0:
        return solution(cols, a, target)
    if not col[0]:
        raise LinAlgError("Singular leading principal minor")
    # f and g are the first and last columns of the current inverse.
    # Appending/prepending a zero leaves just one residual at each end.
    f = g = [1 / col[0]]
    for v in cols:
        v[0] /= col[0]
    for k in range(1, n):
        bottom = col[k:0:-1]
        left = math.sumprod(bottom, f)
        right = math.sumprod(row[1 : k + 1], g)
        pivot = 1 - left * right
        if not pivot:
            raise LinAlgError("Singular leading principal minor")
        u = f + [0.0]
        v = [0.0] + g
        f = [(s - left * t) / pivot for s, t in zip(u, v)]
        g = [(t - right * s) / pivot for s, t in zip(u, v)]
        for x in cols:
            correction = x[k] - math.sumprod(bottom, x[:k])
            for i in range(k):
                x[i] += correction * g[i]
            x[k] = correction * g[k]
    return solution(cols, a, target)


def _circulant_inverse(col, singular, tol, transform):
    values = transform(col)
    if tol is None:
        tol = max(map(abs, values)) * len(col) * sys.float_info.epsilon
    if singular == "raise" and any(abs(v) <= tol for v in values):
        raise LinAlgError("Circulant matrix is singular")
    return [0j if abs(v) <= tol else 1 / v for v in values]


def solve_circulant(
    c, b, singular="raise", tol=None, caxis=-1, baxis=0, outaxis=0
):
    """Solve circulant systems along selected axes by Fourier diagonalization."""
    if singular not in ("raise", "lstsq"):
        raise ValueError("Expected singular='raise' or 'lstsq'")
    if tol is not None and not tol >= 0:
        raise ValueError("Expected a nonnegative singularity tolerance")
    a = numeric_array(c)
    rhs = numeric_array(b)
    left = Vectors.along(a, caxis)
    right = Vectors.along(rhs, baxis)
    n = left.length
    if right.length != n or not n:
        raise ValueError("Expected equal, nonempty core dimensions")
    shape = _broadcast_shape(left.array, right.array)
    axis = _axis_index(outaxis, len(shape))
    target = dtype(a, rhs)
    real = target not in ("complex64", "complex128")
    transform = real_forward if real else forward
    if a.size == n:
        # A single coefficient vector is common to all right-hand sides.
        factors = repeat(
            _circulant_inverse(next(iter(left)), singular, tol, transform)
        )
    else:
        coeffs = Vectors(broadcast_view(left.array, shape), -1)
        factors = (
            _circulant_inverse(row, singular, tol, transform) for row in coeffs
        )
    vectors = Vectors(broadcast_view(right.array, shape), -1)
    data = []
    for row, spectrum in zip(vectors, factors):
        product = [v * w for v, w in zip(transform(row), spectrum)]
        solved = real_inverse(product, n) if real else inverse(product)
        data.extend(v / n for v in solved)
    result = _result(data, shape, target)
    axes = list(range(len(shape)))
    axes.insert(axis, axes.pop())
    return result.transpose(axes)
