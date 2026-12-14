"""Direct solvers on packed bands, without constructing a dense matrix."""

import math
import operator

from piko.science.linalg._matrix import (
    LinAlgError,
    array,
    columns,
    dtype,
    matrix,
    rows,
    solution,
)


def _tridiagonal(bands, cols):
    # A row interchange can add one extra superdiagonal. Keep it
    # separately so the common three-diagonal case remains linear.
    upper, diag, lower = bands
    n = len(diag)
    extra = [0.0] * n
    for i in range(n - 1):
        if abs(diag[i]) >= abs(lower[i]):
            if not diag[i]:
                raise LinAlgError("Singular banded matrix")
            factor = lower[i] / diag[i]
            diag[i + 1] -= factor * upper[i + 1]
            for col in cols:
                col[i + 1] -= factor * col[i]
        else:
            factor = diag[i] / lower[i]
            diag[i] = lower[i]
            diag[i + 1], upper[i + 1] = (
                upper[i + 1] - factor * diag[i + 1],
                diag[i + 1],
            )
            if i + 2 < n:
                extra[i] = upper[i + 2]
                upper[i + 2] *= -factor
            for col in cols:
                col[i], col[i + 1] = col[i + 1], col[i] - factor * col[i + 1]
    if n and not diag[-1]:
        raise LinAlgError("Singular banded matrix")
    for col in cols:
        if n:
            col[-1] /= diag[-1]
        if n >= 2:
            col[-2] = (col[-2] - upper[-1] * col[-1]) / diag[-2]
        for i in range(n - 3, -1, -1):
            col[i] = (
                col[i] - upper[i + 1] * col[i + 1] - extra[i] * col[i + 2]
            ) / diag[i]


def _eliminate(bands, lower, upper, cols):
    n = len(bands[0])
    # At most lower extra superdiagonals can be filled by pivoting.
    # B[d+i-j][j] represents A[i,j] throughout elimination.
    d = lower + upper
    bands = [[0.0] * n for _ in range(lower)] + bands
    for i in range(n):
        depth = min(lower, n - i - 1)
        width = min(d, n - i - 1)
        pivot = 0
        largest = abs(bands[d][i])
        for r in range(1, depth + 1):
            value = abs(bands[d + r][i])
            if value > largest:
                pivot, largest = r, value
        if not largest:
            raise LinAlgError("Singular banded matrix")
        if pivot:
            for j in range(width + 1):
                a, b = bands[d - j], bands[d + pivot - j]
                a[i + j], b[i + j] = b[i + j], a[i + j]
            for col in cols:
                col[i], col[i + pivot] = col[i + pivot], col[i]
        for r in range(1, depth + 1):
            factor = bands[d + r][i] / bands[d][i]
            if not factor:
                continue
            for j in range(1, width + 1):
                bands[d + r - j][i + j] -= factor * bands[d - j][i + j]
            for col in cols:
                col[i + r] -= factor * col[i]
    for i in range(n - 1, -1, -1):
        stop = min(i + d + 1, n)
        weights = [bands[d + i - j][j] for j in range(i + 1, stop)]
        for col in cols:
            col[i] = (
                col[i] - math.sumprod(weights, col[i + 1 : stop])
            ) / bands[d][i]


def solve_banded(
    l_and_u, ab, b, overwrite_ab=False, overwrite_b=False, check_finite=True
):
    """Solve a system stored by diagonals, with ab[u+i-j,j] equal to A[i,j]."""
    lower, upper = map(operator.index, l_and_u)
    a = matrix(ab, check_finite, square=False)
    if min(lower, upper) < 0 or a.shape[0] != lower + upper + 1:
        raise ValueError("Expected lower + upper + 1 diagonals")
    b, cols = columns(b, a.shape[1], check_finite)
    if lower == upper == 1:
        _tridiagonal(rows(a), cols)
    else:
        _eliminate(rows(a), lower, upper, cols)
    return solution(cols, b, dtype(a, b))


def _lower_bands(a, lower):
    bands = rows(a)
    if not bands:
        raise ValueError("Expected at least the main diagonal")
    if not lower:
        bands.reverse()
        # Align the conjugate transpose at the beginning of each band.
        for k in range(1, len(bands)):
            bands[k] = [v.conjugate() for v in bands[k][k:]] + bands[k][:k]
    return bands


def _factor(bands):
    diag = bands[0]
    n = len(diag)
    for i in range(n):
        if diag[i].real <= 0:
            raise LinAlgError("Matrix is not positive definite")
        pivot = diag[i] = math.sqrt(diag[i].real)
        stop = min(len(bands), n - i)
        for k in range(1, stop):
            bands[k][i] /= pivot
        # Apply the rank-one update to the trailing band only.
        for k in range(1, stop):
            adjoint = bands[k][i].conjugate()
            for j in range(k, stop):
                bands[j - k][i + k] -= bands[j][i] * adjoint


def cholesky_banded(ab, overwrite_ab=False, lower=False, check_finite=True):
    """Factor a positive-definite Hermitian band in upper or lower storage."""
    a = matrix(ab, check_finite, square=False)
    bands = _lower_bands(a, lower)
    _factor(bands)
    if not lower:
        for k in range(1, len(bands)):
            bands[k] = bands[k][-k:] + [v.conjugate() for v in bands[k][:-k]]
        bands.reverse()
    return array(bands, a.shape, dtype(a))


def _solve_positive(a, b, lower, check_finite, *, factor):
    a = matrix(a, check_finite, square=False)
    n = a.shape[1]
    b, cols = columns(b, n, check_finite)
    bands = _lower_bands(a, lower)
    if factor:
        _factor(bands)
    for i in range(n):
        diag = bands[0][i]
        if not diag:
            raise LinAlgError("Singular Cholesky factor")
        stop = min(len(bands), n - i)
        for col in cols:
            col[i] /= diag
            for k in range(1, stop):
                col[i + k] -= bands[k][i] * col[i]
    for i in range(n - 1, -1, -1):
        stop = min(len(bands), n - i)
        for col in cols:
            for k in range(1, stop):
                col[i] -= bands[k][i].conjugate() * col[i + k]
            col[i] /= bands[0][i].conjugate()
    return solution(cols, b, dtype(a, b))


def solveh_banded(
    ab,
    b,
    overwrite_ab=False,
    overwrite_b=False,
    lower=False,
    check_finite=True,
):
    """Solve a positive-definite Hermitian banded system by Cholesky factorization."""
    return _solve_positive(ab, b, lower, check_finite, factor=True)


def cho_solve_banded(cb_and_lower, b, overwrite_b=False, check_finite=True):
    """Reuse a packed Cholesky factor and a flag specifying its triangle."""
    cb, lower = cb_and_lower
    return _solve_positive(cb, b, lower, check_finite, factor=False)
