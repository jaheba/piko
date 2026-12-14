"""Matrix equations via triangular Schur factors."""

import math
import sys
import warnings

from piko.np._dtype import _promote
from piko.science.linalg._lu import _factor, _solve_factor
from piko.science.linalg._matrix import (
    LinAlgError,
    LinAlgWarning,
    array,
    dtype,
    matrix,
    multiply,
    rows,
    transpose,
)
from piko.science.linalg._schur import triangular


def _solve_columns(t, u, f, discrete):
    # Solve T X + X U.H = F or X - T X U.H = F, one column
    # at a time from the right. Storage stays proportional to F.
    m, n = len(t), len(u)
    result = [[0.0] * n for _ in range(m)]
    perturbed = False
    for j in reversed(range(n)):
        weights = [x.conjugate() for x in u[j][j + 1 :]]
        previous = [math.sumprod(row[j + 1 :], weights) for row in result]
        d = u[j][j].conjugate()
        if discrete:
            previous = [
                math.sumprod(row[i:], previous[i:]) for i, row in enumerate(t)
            ]
        column = [0.0] * m
        for i in reversed(range(m)):
            diag = t[i][i]
            tail = math.sumprod(t[i][i + 1 :], column[i + 1 :])
            if discrete:
                rhs = f[i][j] + previous[i] + d * tail
                pivot = 1 - d * diag
                size = max(1.0, abs(d * diag))
            else:
                rhs = f[i][j] - previous[i] - tail
                pivot = diag + d
                size = max(abs(diag), abs(d))
            floor = max(sys.float_info.min, size * sys.float_info.epsilon)
            if abs(pivot) < floor:
                pivot = floor
                perturbed = True
            result[i][j] = column[i] = rhs / pivot
    if perturbed:
        warnings.warn(
            "Nearly singular matrix equation. Small denominators were perturbed.",
            LinAlgWarning,
            stacklevel=4,
        )
    return result


def _bartels_stewart(a, b, q, discrete=False):
    # A = V T V.H and B.H = W U W.H. Lyapunov equations need only
    # one decomposition since B.H = A.
    t, vh = triangular(a)
    u, wh = (t, vh) if b is None else triangular(transpose(b, True))
    f = multiply(multiply(vh, q), transpose(wh, True))
    y = _solve_columns(t, u, f, discrete)
    return multiply(multiply(transpose(vh, True), y), wh)


def _finish(result, shape, target):
    if target.startswith("float"):
        result = ([x.real for x in row] for row in result)
    return array(result, shape, target)


def solve_sylvester(a, b, q):
    """Solve A X + X B = Q for a rectangular matrix X."""
    a, b, q = matrix(a, True), matrix(b, True), matrix(q, True, square=False)
    if q.shape != (a.shape[0], b.shape[0]):
        raise ValueError(
            "Q must have one row per row of A and one column per column of B"
        )
    target = _promote(dtype(a, b), q.dtype)
    if not q.size:
        return q.astype(target)
    result = _bartels_stewart(rows(a), rows(b), rows(q))
    return _finish(result, q.shape, target)


def _cayley(a, q):
    # Transform the discrete equation to continuous form by solving
    # against A+I on both sides, reusing one factorization.
    n = len(a)
    lu = [row.copy() for row in a]
    for i in range(n):
        lu[i][i] += 1
        a[i][i] -= 1
    pivots, singular = _factor(lu, n)
    if singular is not None:
        raise LinAlgError(
            "The bilinear transformation requires nonsingular A+I"
        )
    cols = transpose(a)
    rhs = transpose(q)
    _solve_factor(lu, pivots, cols + rhs, 0)
    adjoint = [[v.conjugate() for v in row] for row in transpose(rhs)]
    _solve_factor(lu, pivots, adjoint, 0)
    return transpose(cols), [
        [-2 * v.conjugate() for v in row] for row in adjoint
    ]


def _lyapunov(a, q, discrete, method):
    a, q = matrix(a, True), matrix(q, True)
    if q.shape != a.shape:
        raise ValueError("Expected A and Q to have the same shape")
    target = dtype(a, q)
    if not q.size:
        return q.astype(target)
    data, rhs = rows(a), rows(q)
    if method == "bilinear":
        data, rhs = _cayley(data, rhs)
        discrete = False
    result = _bartels_stewart(data, None, rhs, discrete)
    return _finish(result, q.shape, target)


def solve_continuous_lyapunov(a, q):
    """Solve A X + X A.H = Q."""
    return _lyapunov(a, q, False, None)


def solve_discrete_lyapunov(a, q, method=None):
    """Solve A X A.H - X + Q = 0 by direct or bilinear reduction."""
    if method not in (None, "direct", "bilinear"):
        raise ValueError("Expected direct or bilinear")
    return _lyapunov(a, q, True, method)
