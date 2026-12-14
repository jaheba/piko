"""Polar decompositions and angles between column spaces."""

import math

from piko.np._array import _result
from piko.science.linalg._matrix import (
    _real_dtype,
    array,
    dtype,
    matrix,
    multiply,
    rows,
    transpose,
)
from piko.science.linalg._svd import _decompose, _jacobi, _rank


def _unitary(left, right):
    return multiply(
        transpose(left), [[v.conjugate() for v in column] for column in right]
    )


def polar(a, side="right"):
    """Return a partial isometry and the positive factor on the chosen side."""
    if side not in ("left", "right"):
        raise ValueError("Expected left or right")
    a = matrix(a, True, square=False)
    m, n = a.shape
    target = dtype(a)
    left, s, right = _decompose(a)
    basis, size = (right, n) if side == "right" else (left, m)
    u = array(_unitary(left, right), a.shape, target)
    scaled = [
        [x * value for x in col] for value, col in zip(s, basis, strict=True)
    ]
    p = _unitary(scaled, basis) if s else [[0.0] * size for _ in range(size)]
    return u, array(p, (size, size), target)


def orthogonal_procrustes(A, B, check_finite=True):
    """Minimize the Frobenius norm of A R - B over unitary R."""
    a, b = (
        matrix(A, check_finite, square=False),
        matrix(B, check_finite, square=False),
    )
    if a.shape != b.shape:
        raise ValueError("Procrustes matrices must have equal shape")
    m, n = a.shape
    target = dtype(a, b)
    # Compute A.H @ B in column order for the SVD.
    if not m:
        data = [[0.0] * n for _ in range(n)]
    else:
        data = multiply(
            rows(b.T), [[x.conjugate() for x in row] for row in rows(a)]
        )
    left, s, right = _jacobi(data, n, n, False, True)
    return array(_unitary(left, right), (n, n), target), math.fsum(s)


def _basis(a):
    cols, s, _ = _decompose(a, vectors="left")
    rank = _rank(s, a.shape, dtype(a), None)
    return cols[:rank]


def subspace_angles(A, B):
    """Return descending principal angles between two column spaces."""
    a, b = matrix(A, True, square=False), matrix(B, True, square=False)
    if a.shape[0] != b.shape[0]:
        raise ValueError("Expected inputs with equal row counts")
    target = _real_dtype(dtype(a, b))
    big, small = _basis(a), _basis(b)
    if len(big) < len(small):
        big, small = small, big
    n = len(small)
    if not n:
        return _result([], (0,), target)
    # Each column contains one small basis vector's coordinates in big.
    cross = multiply(small, transpose(big, True))
    _, cosines, _ = _jacobi(
        [col.copy() for col in cross], len(big), n, False, False
    )
    cosines.reverse()
    if cosines[-1] > math.sqrt(0.5):
        # Resolve small angles via the singular values of the projection
        # residual. Their cosines may have rounded all the way to one.
        projection = multiply(cross, big)
        residual = [
            [x - y for x, y in zip(u, v, strict=True)]
            for u, v in zip(small, projection, strict=True)
        ]
        _, sines, _ = _jacobi(residual, a.shape[0], n, False, False)
    else:
        sines = [1.0] * n
    values = [
        math.asin(min(s, 1.0)) if c > math.sqrt(0.5) else math.acos(c)
        for c, s in zip(cosines, sines, strict=True)
    ]
    return _result(values, (n,), target)
