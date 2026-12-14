"""Array conversion and triangular kernels shared by dense solvers."""

import cmath
import math
import sys
from itertools import batched, chain

from piko.np._array import _result
from piko.np._dtype import _promote
from piko.science._axis import numeric_array


class LinAlgError(ValueError):
    """Raised when a matrix factorization or solve cannot be completed."""


class LinAlgWarning(RuntimeWarning):
    """Report a numerical issue when a partial factorization is available."""


def checked(a, check_finite):
    a = numeric_array(a)
    if check_finite:
        finite = cmath.isfinite if a.dtype.kind == "c" else math.isfinite
        if not all(map(finite, a._flat())):
            raise ValueError("Array must not contain infinities or NaNs")
    return a


def matrix(a, check_finite, *, square=True):
    a = checked(a, check_finite)
    if a.ndim != 2:
        raise ValueError("Expected a two-dimensional matrix")
    if square and a.shape[0] != a.shape[1]:
        raise ValueError("Expected a square matrix")
    return a


def dtype(a, b=None):
    target = _promote(a.dtype, "float32")
    return target if b is None else _promote(target, b.dtype)


def _real_dtype(target):
    return "float32" if target in ("float32", "complex64") else "float64"


def _eps(target):
    return (
        2.0**-23
        if _real_dtype(target) == "float32"
        else sys.float_info.epsilon
    )


def _rotate(x, y, c, s):
    adjoint = s.conjugate()
    for i, (a, b) in enumerate(zip(x, y)):
        x[i] = c * a - adjoint * b
        y[i] = s * a + c * b


def rows(a):
    # Work in private native lists so elimination never aliases an input
    # or pays for scalar ndarray indexing in the inner loops.
    n, m = a.shape
    if not m:
        return [[] for _ in range(n)]
    data = a._flat()
    if a.dtype.kind not in "fc":
        data = map(float, data)
    return list(map(list, batched(data, m, strict=True)))


def columns(b, n, check_finite):
    b = checked(b, check_finite)
    if b.ndim not in (1, 2) or b.shape[0] != n:
        raise ValueError(
            "Expected a vector or matrix with a matching row count"
        )
    if b.ndim == 1:
        data = b._flat()
        return b, [
            list(data) if b.dtype.kind in "fc" else list(map(float, data))
        ]
    return b, rows(b.T)


def array(data, shape, target):
    result = _result(chain.from_iterable(data), shape, target)
    if len(result._data) != math.prod(shape):
        raise ValueError("Matrix output does not match the requested shape")
    return result


def solution(cols, b, target):
    if b.ndim == 1:
        return _result(cols[0], b.shape, target)
    return array(zip(*cols), b.shape, target)


def transpose(a, conjugate=False):
    if conjugate:
        return [[v.conjugate() for v in column] for column in zip(*a)]
    return list(map(list, zip(*a)))


def multiply(left, right):
    columns = transpose(right)
    return [[math.sumprod(row, col) for col in columns] for row in left]


def _triangle_row(a, i, start, stop):
    # Read just the active triangle, including for transposed factor views.
    row_stride, stride = a._strides
    offset = a._offset + i * row_stride
    pivot = a._data[offset + i * stride]
    if stride > 0:
        values = a._data[
            offset + start * stride : offset + stop * stride : stride
        ]
    else:
        values = [a._data[offset + j * stride] for j in range(start, stop)]
    if a.dtype.kind not in "fc":
        return float(pivot), list(map(float, values))
    return pivot, values


def substitute(a, cols, lower, unit=False, *, conjugate=False):
    """Solve with a triangular matrix in place on RHS columns."""
    n = len(a)
    order = range(n) if lower else range(n - 1, -1, -1)
    packed = not isinstance(a, list)
    for i in order:
        start, stop = (0, i) if lower else (i + 1, n)
        window = slice(start, stop)
        if packed:
            pivot, weights = _triangle_row(a, i, start, stop)
        else:
            pivot, weights = a[i][i], a[i][window]
        if conjugate:
            pivot = pivot.conjugate()
            weights = [v.conjugate() for v in weights]
        if not unit and not pivot:
            raise LinAlgError(f"Singular matrix at diagonal {i}")
        for col in cols:
            value = col[i] - math.sumprod(weights, col[window])
            col[i] = value if unit else value / pivot


def solve_triangular(
    a,
    b,
    trans=0,
    lower=False,
    unit_diagonal=False,
    overwrite_b=False,
    check_finite=True,
):
    """Solve a lower or upper triangular system for one or more right sides."""
    a = matrix(a, check_finite)
    b, cols = columns(b, a.shape[0], check_finite)
    if trans in (1, 2, "T", "C"):
        a = a.T
        lower = not lower
    elif trans not in (0, "N"):
        raise ValueError("Invalid transpose option")
    substitute(
        a,
        cols,
        lower,
        unit_diagonal,
        conjugate=trans in (2, "C") and a.dtype.kind == "c",
    )
    return solution(cols, b, dtype(a, b))
