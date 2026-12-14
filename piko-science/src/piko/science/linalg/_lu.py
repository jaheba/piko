"""Pivoted LU factorization, dense linear equations and determinants."""

import math
import warnings

from piko.np._array import _result
from piko.science._axis import real_array
from piko.science.linalg import _cholesky
from piko.science.linalg._matrix import (
    LinAlgError,
    LinAlgWarning,
    array,
    columns,
    dtype,
    matrix,
    rows,
    solution,
    substitute,
    transpose,
)


def _dense_factor(data, n):
    m = len(data)
    pivots = []
    singular = None
    dot = math.sumprod
    for j in range(n):
        # Left-looking elimination forms each column from completed rows.
        # The prefix products run inside sumprod instead of a Python loop
        # over every entry of each trailing submatrix.
        upper = []
        limit = min(j, m)
        for i in range(limit):
            row = data[i]
            value = row[j] - dot(row[:i], upper)
            row[j] = value
            upper.append(value)
        if j >= m:
            continue
        pivot = j
        biggest = 0.0
        for i in range(j, m):
            row = data[i]
            value = row[j] - dot(row[:j], upper)
            row[j] = value
            # Complex BLAS pivoting uses the sum of component magnitudes.
            norm = (
                abs(value.real) + abs(value.imag)
                if isinstance(value, complex)
                else abs(value)
            )
            if norm > biggest:
                pivot, biggest = i, norm
        pivots.append(pivot)
        data[j], data[pivot] = data[pivot], data[j]
        diagonal = data[j][j]
        if diagonal:
            for i in range(j + 1, m):
                data[i][j] /= diagonal
        elif singular is None:
            singular = j
    return pivots, singular


def _factor(data, n):
    m = len(data)
    # Row elimination avoids work for zero multipliers and has less
    # setup for small matrices. Longer dense rows favor prefix products.
    if min(m, n) >= 24 and sum(row.count(0.0) for row in data) < m * n // 2:
        return _dense_factor(data, n)
    pivots = []
    singular = None

    # Complex BLAS pivoting uses the sum of component magnitudes.
    def magnitude(v):
        return abs(v.real) + abs(v.imag)

    norm = magnitude if m and n and isinstance(data[0][0], complex) else abs
    for i in range(min(m, n)):
        pivot = max(range(i, m), key=lambda j: norm(data[j][i]))
        pivots.append(pivot)
        data[i], data[pivot] = data[pivot], data[i]
        top = data[i]
        if not top[i]:
            if singular is None:
                singular = i
            continue
        remaining = range(i + 1, n)
        for j in range(i + 1, m):
            row = data[j]
            if not row[i]:
                continue
            multiplier = row[i] / top[i]
            row[i] = multiplier
            for k in remaining:
                row[k] -= multiplier * top[k]
    return pivots, singular


def lu_factor(a, overwrite_a=False, check_finite=True):
    """Pack L and U in one matrix and return the successive pivot indices."""
    a = matrix(a, check_finite, square=False)
    data = rows(a)
    pivots, singular = _factor(data, a.shape[1])
    if singular is not None:
        warnings.warn(
            f"Zero diagonal at index {singular}. Matrix is singular.",
            LinAlgWarning,
            stacklevel=2,
        )
    return array(data, a.shape, dtype(a)), _result(
        pivots, (len(pivots),), "int32"
    )


def _identity(n):
    rows = [[0.0] * n for _ in range(n)]
    for i, row in enumerate(rows):
        row[i] = 1.0
    return rows


def lu(
    a, permute_l=False, overwrite_a=False, check_finite=True, p_indices=False
):
    """Factor a rectangular matrix into permutation, lower and upper parts."""
    a = matrix(a, check_finite, square=False)
    m, n = a.shape
    k = min(m, n)
    data = rows(a)
    pivots, _ = _factor(data, n)
    # A=P L U. Undo successive row interchanges in reverse order.
    order = list(range(m if k else 0))
    for i in reversed(range(k)):
        j = pivots[i]
        order[i], order[j] = order[j], order[i]
    lower = [
        row[:i] + [1.0] + [0.0] * (k - i - 1) if i < k else row[:k]
        for i, row in enumerate(data)
    ]
    upper = [[0.0] * i + row[i:] for i, row in enumerate(data[:k])]
    target = dtype(a)
    u = array(upper, (k, n), target)
    if permute_l:
        return array((lower[i] for i in order), (m, k), target), u
    if p_indices:
        p = _result(order, (len(order),), "int32")
    else:
        identity = _identity(len(order))
        real = "float32" if target in ("float32", "complex64") else "float64"
        p = array((identity[i] for i in order), (len(order), len(order)), real)
    return p, array(lower, (m, k), target), u


def _permute(cols, pivots, reverse=False):
    order = range(len(pivots))
    for i in reversed(order) if reverse else order:
        j = pivots[i]
        if i != j:
            for column in cols:
                column[i], column[j] = column[j], column[i]


def _solve_factor(data, pivots, cols, trans):
    if trans == 0:
        _permute(cols, pivots)
        substitute(data, cols, True, unit=True)
        substitute(data, cols, False)
    elif trans in (1, 2):
        data = transpose(data) if isinstance(data, list) else data.T
        substitute(data, cols, True, conjugate=trans == 2)
        substitute(data, cols, False, unit=True, conjugate=trans == 2)
        _permute(cols, pivots, reverse=True)
    else:
        raise ValueError("trans must be 0, 1 or 2")


def lu_solve(lu_and_piv, b, trans=0, overwrite_b=False, check_finite=True):
    """Solve a system, its transpose or its adjoint from packed LU factors."""
    a, pivots = lu_and_piv
    a = matrix(a, check_finite)
    n = a.shape[0]
    b, cols = columns(b, n, check_finite)
    pivots = real_array(pivots)
    if pivots.shape != (n,) or pivots.dtype.kind not in "iu":
        raise ValueError("Expected one integer pivot per row")
    indices = list(pivots._flat())
    if any(not i <= j < n for i, j in enumerate(indices)):
        raise ValueError("Invalid pivot indices")
    _solve_factor(a, indices, cols, trans)
    return solution(cols, b, dtype(a, b))


def _solve(a, cols, assume_a, lower, transposed=False):
    data = rows(a)
    n = len(data)
    complex_input = a.dtype.kind == "c"
    if transposed and complex_input:
        raise NotImplementedError("Transposed complex solve requires lu_solve")
    if assume_a in ("pos", "positive definite"):
        factor = _cholesky.factor(data, lower, complex_input)
        _cholesky.solve_factor(factor, cols, True, complex_input)
        return
    if assume_a in ("upper triangular", "lower triangular"):
        lower = assume_a == "lower triangular"
        if transposed:
            data = transpose(data)
            lower = not lower
        substitute(data, cols, lower)
        return
    if assume_a == "diagonal":
        for i, row in enumerate(data):
            if not row[i]:
                raise LinAlgError("Singular matrix")
            for column in cols:
                column[i] /= row[i]
        return
    if assume_a in ("sym", "symmetric", "her", "hermitian"):
        hermitian = assume_a in ("her", "hermitian")
        for i, row in enumerate(data):
            if hermitian:
                row[i] = row[i].real
            for j in range(i) if lower else range(i + 1, n):
                data[j][i] = row[j].conjugate() if hermitian else row[j]
    elif assume_a not in (None, "gen", "general"):
        raise ValueError("Unsupported matrix structure")
    pivots, singular = _factor(data, n)
    if singular is not None:
        raise LinAlgError("Singular matrix")
    _solve_factor(data, pivots, cols, int(transposed))


def solve(
    a,
    b,
    lower=False,
    overwrite_a=False,
    overwrite_b=False,
    check_finite=True,
    assume_a=None,
    transposed=False,
):
    """Solve a square dense system of linear equations."""
    a = matrix(a, check_finite)
    b, cols = columns(b, a.shape[0], check_finite)
    _solve(a, cols, assume_a, lower, transposed)
    return solution(cols, b, dtype(a, b))


def inv(
    a, overwrite_a=False, check_finite=True, *, assume_a=None, lower=False
):
    """Compute a matrix inverse by solving against the identity."""
    a = matrix(a, check_finite)
    cols = _identity(a.shape[0])
    _solve(a, cols, assume_a, lower)
    return array(zip(*cols), a.shape, dtype(a))


def det(a, overwrite_a=False, check_finite=True):
    """Compute the determinant of a square matrix by pivoted elimination."""
    a = matrix(a, check_finite)
    data = rows(a)
    pivots, singular = _factor(data, a.shape[0])
    complex_input = a.dtype.kind == "c"
    if singular is not None:
        return 0j if complex_input else 0.0
    # Split powers of two from each diagonal entry to avoid intermediate
    # overflow when large and small factors cancel in the product.
    mantissa = 1 + 0j if complex_input else 1.0
    exponent = 0
    for i, j in enumerate(pivots):
        v = data[i][i]
        shift = math.frexp(max(abs(v.real), abs(v.imag)))[1]
        term = math.ldexp(v.real, -shift)
        if complex_input:
            term = complex(term, math.ldexp(v.imag, -shift))
        mantissa *= term if i == j else -term
        exponent += shift
        if i % 256 == 255:
            # Even normalized factors can shrink the product below
            # the subnormal range on a large diagonal matrix.
            adjustment = math.frexp(abs(mantissa))[1]
            mantissa *= math.ldexp(1.0, -adjustment)
            exponent += adjustment

    def restore(x):
        try:
            return math.ldexp(x, exponent)
        except OverflowError:
            return math.copysign(math.inf, x)

    if complex_input:
        return complex(restore(mantissa.real), restore(mantissa.imag))
    return restore(mantissa)
